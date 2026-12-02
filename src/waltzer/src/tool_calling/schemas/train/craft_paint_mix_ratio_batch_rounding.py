"""Size exact-ratio batches of nonhazardous home craft paint; arithmetic only."""

from math import gcd, lcm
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


def _quantum(ratio, steps):
    return lcm(*(step // gcd(step, part) for step, part in zip(steps, ratio)))


def _fixtures():
    rng = Random(502817)
    cards = rng.sample(range(1000, 10000), 440)
    shelves = rng.sample(range(1000, 10000), 440)
    kinds = [i % 4 for i in range(440)]
    rng.shuffle(kinds)
    for card, shelf, kind in zip(cards, shelves, kinds):
        colors = tuple(
            rng.sample(("ochre", "blue", "mint", "coral", "plum", "cream", "gray"), 2)
        )
        left, right = rng.randint(1, 5), rng.randint(1, 5)
        divisor = gcd(left, right)
        ratio = left // divisor, right // divisor
        scale = rng.randint(1, 4)
        written = tuple(part * scale for part in ratio)
        steps = rng.randint(1, 5), rng.randint(1, 5)
        quantum = _quantum(ratio, steps)
        if quantum == 1 and kind in (1, 3):
            steps = 2 * ratio[0], steps[1]
            quantum = _quantum(ratio, steps)
        base = quantum * rng.randint(4, 6)
        first = base - (1 if kind in (1, 3) else 0)
        target = sum(ratio) * first - rng.randrange(sum(ratio))
        stock = [part * base + rng.randint(0, 12) for part in ratio]
        if kind in (2, 3):
            short = rng.randrange(2)
            stock[short] = ratio[short] * base - rng.randint(1, 2)
        yield f"P{card}", f"S{shelf}", colors, written, steps, tuple(stock), target


RECIPES = {}
SHELVES = {}
for _card, _shelf, _colors, _written, _steps, _stock, _target in _fixtures():
    RECIPES[_card] = (_shelf, _written, _target)
    SHELVES[_shelf] = (_colors, _steps, _stock)


def _by_color(colors, amounts):
    return ", ".join(f"{c} {ml}" for c, ml in zip(colors, amounts))


def _read(card):
    shelf, written, _ = RECIPES[card]
    colors, _, _ = SHELVES[shelf]
    return {"parts": _by_color(colors, written), "shelf": shelf}


def _supply(shelf):
    colors, steps, stock = SHELVES[shelf]
    return {"stock_ml": _by_color(colors, stock), "step_ml": _by_color(colors, steps)}


def _inputs(card, shelf):
    assigned, written, _ = RECIPES[card]
    if assigned != shelf:
        raise ValueError("Shelf does not match paint card")
    colors, steps, stock = SHELVES[shelf]
    divisor = gcd(*written)
    return colors, tuple(part // divisor for part in written), steps, stock


def _shortages(colors, amounts, stock):
    return [
        f"{c} short {need - have} mL"
        for c, need, have in zip(colors, amounts, stock)
        if need > have
    ]


def _batch(card, shelf, minimum_ml):
    colors, ratio, steps, stock = _inputs(card, shelf)
    minimum = int(minimum_ml)
    first = (minimum + sum(ratio) - 1) // sum(ratio)
    quantum = _quantum(ratio, steps)
    multiplier = ((first + quantum - 1) // quantum) * quantum
    amounts = tuple(part * multiplier for part in ratio)
    too_fine = [c for c, part, step in zip(colors, ratio, steps) if first * part % step]
    shortage = _shortages(colors, amounts, stock)
    label = "No stocked batch; smallest legal batch" if shortage else "Smallest batch"
    report = [f"{label}: {sum(amounts)} mL ({_by_color(colors, amounts)} mL)"]
    if too_fine:
        report.append(
            f"the {sum(ratio) * first} mL ratio-only candidate misses increments for {', '.join(too_fine)}"
        )
    if shortage:
        report.extend(shortage)
    return {"finding": "; ".join(report)}


def _audit(card, pair_ml):
    shelf, _, _ = RECIPES[card]
    colors, ratio, steps, stock = _inputs(card, shelf)
    left, right = map(int, pair_ml.split("/"))
    amounts = left, right
    findings = []
    if min(amounts) <= 0 or left * ratio[1] != right * ratio[0]:
        findings.append("not the exact recipe ratio")
    bad = [c for c, ml, step in zip(colors, amounts, steps) if ml % step]
    if bad:
        findings.append(f"off increment: {', '.join(bad)}")
    findings.extend(_shortages(colors, amounts, stock))
    return {
        "finding": "; ".join(findings)
        if findings
        else "Exact ratio, on both increments, and within stock"
    }


def _compare(shelf, color, observed_ml):
    colors, _, stock = SHELVES[shelf]
    logged = stock[colors.index(color)]
    if logged == int(observed_ml):
        return {"finding": f"{color}: both measurements give {logged} mL"}
    return {
        "finding": f"{color}: cup reads {observed_ml} mL; shelf log has {logged} mL"
    }


def _cases(rng, count):
    for card in rng.sample(list(RECIPES), count):
        shelf, _, target = RECIPES[card]
        colors, ratio, steps, stock = _inputs(card, shelf)
        color_idx = rng.randrange(2)
        quantum = _quantum(ratio, steps)
        first = (target + sum(ratio) - 1) // sum(ratio)
        multiplier = rng.choice((first, first + 1, quantum, 2 * quantum))
        candidate = [part * multiplier for part in ratio]
        candidate[0] += rng.choice((0, 0, 0, 1))
        yield {
            "card": card,
            "shelf": shelf,
            "minimum": target,
            "color": colors[color_idx],
            "observed": stock[color_idx] + rng.choice((0, 0, -2, 3, 4)),
            "pair": f"{candidate[0]}/{candidate[1]}",
        }


CARD = Parameter(("card", "paint_recipe"))
SHELF = Parameter(("shelf", "paint_stock_ref"))
READ = Call("recipe", card="{card}", save_as="recipe")

SCHEMA = Schema(
    "craft_paint_mix_ratio_batch_rounding",
    (
        Tool(
            "recipe",
            ("read_paint_ratio", "craft_color_formula"),
            (
                "Read home craft paint parts in recipe order and the assigned shelf.",
                "Get the written paint ratio and stock reference.",
            ),
            (CARD,),
        ),
        Tool(
            "supply",
            ("read_paint_shelf", "paint_amounts_and_steps"),
            (
                "Read stock and measuring increments in mL per color.",
                "List logged quantities and permitted mL steps for each paint.",
            ),
            (SHELF,),
        ),
        Tool(
            "batch",
            ("minimum_exact_paint_batch", "round_ratio_batch"),
            (
                "Find the least exact-ratio batch on both increments at or above a minimum in mL; check stock.",
                "Size the smallest legal batch reaching the mL target and flag increment or inventory limits.",
            ),
            (CARD, SHELF, Parameter(("minimum_ml", "target_floor_ml"))),
        ),
        Tool(
            "audit",
            ("check_paint_amount_pair", "audit_paint_batch_pair"),
            (
                "Check a supplied mL pair left/right in recipe order for ratio, increments and stock.",
                "Audit two slash-separated amounts in recipe order; do not resize.",
            ),
            (CARD, Parameter(("pair_ml", "recipe_order_ml"))),
        ),
        Tool(
            "compare",
            ("compare_paint_cup_reading", "audit_logged_paint_ml"),
            (
                "Compare the independently observed mL of one paint with the shelf log.",
                "Check a cup reading against recorded stock without editing it.",
            ),
            (
                SHELF,
                Parameter(("color", "paint_color")),
                Parameter(("observed_ml", "cup_ml")),
            ),
        ),
    ),
    (
        Task(
            "read_recipe",
            (
                (
                    User(
                        (
                            "What paint parts and shelf are written on craft recipe {card}? Don't scale it.",
                            "For {card}, read the original parts in order and the listed shelf reference.",
                            "I only need the written ratio and linked stock shelf for {card}.",
                        )
                    ),
                    READ,
                    Assistant(
                        (
                            "Parts in recipe order: {recipe.parts}; shelf {recipe.shelf}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "stock_without_recipe",
            (
                (
                    User(
                        (
                            "Show mL in stock and the measuring increments on paint shelf {shelf}. I don't have a ratio yet.",
                            "For {shelf}, read amounts and step sizes only; no batch calculation without a recipe.",
                            "What's logged by color for shelf {shelf}, and how finely can each amount be measured? Don't allocate paint.",
                        )
                    ),
                    Call("supply", shelf="{shelf}"),
                    Assistant(
                        (
                            "Stock mL: {result.stock_ml}; increments mL: {result.step_ml}. No batch sized.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "minimum_exact_batch",
            (
                (
                    User(
                        (
                            "Find the smallest exact-ratio batch for {card} of at least {minimum} mL. Use its shelf's separate increments and check stock.",
                            "I need no less than {minimum} mL of home craft paint from {card}. Use the linked shelf to size a discrete exact-ratio batch and flag shortages.",
                            "For {card}, what is the least batch at or above {minimum} mL that keeps the ratio and fits the measuring steps? Check available paint too.",
                        )
                    ),
                    READ,
                    Call(
                        "batch",
                        card="{card}",
                        shelf="{recipe.shelf}",
                        minimum_ml="{minimum}",
                    ),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_proposed_pair",
            (
                (
                    User(
                        (
                            "My proposed {card} amounts are {pair} mL in recipe order. Check exact ratio, increments and stock; no new batch.",
                            "Audit {pair} mL (first/second as printed) for {card}. Are ratio, allowed steps and available paint all OK?",
                            "For {card}, test these two mL amounts in recipe order: {pair}. Tell me everything that fails without resizing.",
                        )
                    ),
                    Call("audit", card="{card}", pair_ml="{pair}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_cup_to_log",
            (
                (
                    User(
                        (
                            "My cup reading for {color} from {shelf} was {observed} mL. Does the stock log agree? Don't change it.",
                            "Compare my independent measurement of {observed} mL of {color} at {shelf} with the logged amount.",
                            "Check {shelf}'s record against my note: {color}, {observed} mL measured. Read only.",
                        )
                    ),
                    Call(
                        "compare",
                        shelf="{shelf}",
                        color="{color}",
                        observed_ml="{observed}",
                    ),
                    Assistant(("{result.finding}. No record changed.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("recipe", _read),
        ("supply", _supply),
        ("batch", _batch),
        ("audit", _audit),
        ("compare", _compare),
    )
}
