"""Plan class distributions from opened packs without issuing stationery."""

from itertools import product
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


COLORS = "RBG"


def _inventory():
    rng = Random(72133)
    size = 240
    codes = iter(rng.sample(range(1000, 10000), 2 * size))
    batches, tallies, seen = {}, {}, set()
    while len(batches) < size:
        single = tuple(rng.randint(0, 4) for _ in COLORS)
        mixed = tuple(rng.randint(0, 3) for _ in COLORS)
        total = tuple(a + b for a, b in zip(single, mixed))
        observed = list(total)
        if rng.random() < 0.4:
            observed[rng.randrange(3)] += 1
        order = rng.sample(list(COLORS), 3)
        first, second = rng.choices(range(2, 7), k=2)
        request_a, request_b = (
            "".join(sorted(allowed)) for allowed in (order[:2], order[1:])
        )
        requests = f"{first}:{request_a};{second}:{request_b}"
        counted = tuple(observed)
        evidence = (single, mixed, requests, counted)
        if evidence in seen:
            continue
        seen.add(evidence)
        batch, audit = f"P{next(codes)}", f"T{next(codes)}"
        batches[batch] = (single, mixed, audit, requests)
        tallies[audit] = counted
    return batches, tallies


BATCHES, TALLIES = _inventory()


def _encode(counts):
    return "/".join(map(str, counts))


def _decode(text):
    return tuple(map(int, text.split("/")))


def _stock(batch):
    single, mixed, audit, _ = BATCHES[batch]
    return {
        "open_packs": _encode(single),
        "mixed_packs": _encode(mixed),
        "total": _encode(a + b for a, b in zip(single, mixed)),
        "tally": audit,
    }


def _preferences(batch):
    return {"class_requests": BATCHES[batch][3]}


def _tally(sheet):
    return {"hand_count": _encode(TALLIES[sheet])}


def _compare(recorded, observed):
    differences = [
        f"{color} {actual - expected:+d}"
        for color, expected, actual in zip(COLORS, _decode(recorded), _decode(observed))
        if expected != actual
    ]
    return {
        "finding": "the totals agree"
        if not differences
        else "hand count minus pack log: " + ", ".join(differences)
    }


def _class_options(stock, request):
    qty, allowed = request.split(":")
    for counts in product(
        *(range(n + 1) if color in allowed else (0,) for color, n in zip(COLORS, stock))
    ):
        if sum(counts) <= int(qty):
            yield counts


def _plan(stock, requests):
    available = _decode(stock)
    a, b = requests.split(";")
    best = -1
    winners = []
    for first in _class_options(available, a):
        remaining = tuple(have - used for have, used in zip(available, first))
        for second in _class_options(remaining, b):
            served = sum(first) + sum(second)
            if served > best:
                winners.clear()
                best = served
            if served == best:
                left = tuple(have - used for have, used in zip(remaining, second))
                winners.append(
                    f"A {_encode(first)}, B {_encode(second)}, left {_encode(left)}"
                )
    wanted = sum(int(request.split(":")[0]) for request in (a, b))
    return {
        "coverage": f"{best}/{wanted}",
        "optimal_plans": len(winners),
        "examples": "; or ".join(winners[:2]),
    }


def _cases(rng, count):
    for batch in rng.sample(tuple(BATCHES), count):
        yield {"batch": batch, "sheet": BATCHES[batch][2]}


BATCH = Parameter(("batch", "supply_lot"))
SHEET = Parameter(("sheet", "count_card"))
STOCK = Call("stock", batch="{batch}", save_as="packs")
PREFERENCES = Call("preferences", batch="{batch}", save_as="needs")

SCHEMA = Schema(
    id="school_stationery_pack_remainder_distribution",
    offer_all_tools=True,
    tools=(
        Tool(
            "stock",
            ("read_open_packs", "read_pack_log"),
            (
                "Read open and mixed pack counts in red/blue/green order and find the tally reference.",
                "Get logged singles, mixed contents and totals in R/B/G order, plus the count card.",
            ),
            (BATCH,),
        ),
        Tool(
            "preferences",
            ("class_color_requests", "read_class_preferences"),
            (
                "Read A then B as quantity:acceptable color letters, separated by a semicolon.",
                "Look up both class limits and allowed colors (A then B; qty:colors).",
            ),
            (BATCH,),
        ),
        Tool(
            "tally",
            ("read_shelf_tally", "view_hand_count"),
            (
                "Read the independent red/blue/green shelf count by card.",
                "Find the observed R/B/G quantities in a tally sheet.",
            ),
            (SHEET,),
        ),
        Tool(
            "compare",
            ("compare_pack_counts", "reconcile_color_tally"),
            (
                "Compare recorded and observed slash-separated R/B/G counts.",
                "Report discrepancies between the pack log and hand count in R/B/G order.",
            ),
            (
                Parameter(("recorded", "logged_total")),
                Parameter(("observed", "hand_total")),
            ),
        ),
        Tool(
            "plan",
            ("plan_class_distribution", "maximize_class_coverage"),
            (
                "Maximize units across both classes. Input R/B/G stock and A;B requests (qty:colors).",
                "Enumerate best read-only allocations from slash-separated R/B/G stock and two qty:colors requests.",
            ),
            (
                Parameter(("stock", "available_rgb")),
                Parameter(("requests", "class_limits")),
            ),
        ),
    ),
    tasks=(
        Task(
            "plan",
            (
                (
                    User(
                        (
                            "Using logged lot {batch} and its class preferences, cover as many requests as possible. Show up to two best splits and their leftovers. Don't issue anything.",
                            "What's the best coverage from open and mixed packs in {batch}? Respect both class requests, give up to two equally good plans with spare colors, and keep stock unchanged.",
                            "Plan only for {batch}: use the pack log and allowed colors, maximize items given, and show leftovers for up to two optimal splits. Don't hand anything out.",
                        )
                    ),
                    STOCK,
                    PREFERENCES,
                    Call(
                        "plan", stock="{packs.total}", requests="{needs.class_requests}"
                    ),
                    Assistant(
                        (
                            "Coverage: {result.coverage}; {result.optimal_plans} best splits. Red/blue/green: {result.examples}. Nothing issued.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "stock_only",
            (
                (
                    User(
                        (
                            "What is logged in open and mixed packs of {batch}? Keep the sources separate.",
                            "Check pack log {batch} for the red, blue and green counts by pack type.",
                            "I need contents and color totals for {batch} as recorded, not a distribution plan.",
                        )
                    ),
                    STOCK,
                    Assistant(
                        (
                            "Red/blue/green: open {packs.open_packs}, mixed {packs.mixed_packs}, total {packs.total}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "requests_only",
            (
                (
                    User(
                        (
                            "For {batch}, tell me how many each class requested and which colors they'll take.",
                            "Read A and B's preferences for {batch}; no stock check.",
                            "What quantities and acceptable colors are on the class request sheet for {batch}?",
                        )
                    ),
                    PREFERENCES,
                    Assistant(
                        (
                            "Class A then B (quantity: allowed colors, R red/B blue/G green): {needs.class_requests}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "tally_only",
            (
                (
                    User(
                        (
                            "What colors are actually on count card {sheet}? Don't use the pack log.",
                            "Read shelf tally {sheet}; I only need the counted quantities.",
                            "Give me the hand-counted red, blue and green totals on {sheet}.",
                        )
                    ),
                    Call("tally", sheet="{sheet}"),
                    Assistant(("Hand count, red/blue/green: {result.hand_count}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify",
            (
                (
                    User(
                        (
                            "Before any stationery is issued, compare lot {batch}'s pack log with its linked hand count. Report discrepancies only; don't issue.",
                            "Does {batch}'s hand tally corroborate the color totals in the log? Read only; don't distribute yet.",
                            "Check recorded stock for {batch} against the linked shelf tally before we decide on a distribution. Don't issue anything.",
                        )
                    ),
                    STOCK,
                    Call("tally", sheet="{packs.tally}", save_as="shelf"),
                    Call(
                        "compare",
                        recorded="{packs.total}",
                        observed="{shelf.hand_count}",
                    ),
                    Assistant(("Reconciliation: {result.finding}. Nothing issued.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "pending_approval",
            (
                (
                    User(
                        (
                            "Check the logged stock in {batch}. Hand out packs only if the class requests are signed off; I don't have approval yet.",
                            "Read lot {batch}'s stock while we wait for approval. Can you issue anything without confirmed quantities and colors?",
                            "Give me the stock total for {batch}. Only distribute against approved class requests, which we don't have yet.",
                        )
                    ),
                    STOCK,
                    Assistant(
                        (
                            "Logged red/blue/green stock: {packs.total}. Nothing issued; class quantities and allowed colors still need approval.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "stock": (direct_case, _stock),
    "preferences": (direct_case, _preferences),
    "tally": (direct_case, _tally),
    "compare": (direct_case, _compare),
    "plan": (direct_case, _plan),
}
