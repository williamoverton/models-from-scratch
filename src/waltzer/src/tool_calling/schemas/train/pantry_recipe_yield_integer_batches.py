"""Plan whole recipe batches with separate shortfall and surplus limits."""

from functools import partial
from random import Random

from ...schema_types import (
    Assistant,
    Call,
    InvalidCombination,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)

OUTCOMES = ("fit", "short", "excess", "disputed")
DISHES = (
    "Biscuits",
    "Cornbread",
    "Scones",
    "Muffins",
    "Flatbread",
    "Pancakes",
    "Rolls",
)
INGREDIENTS = ("flour", "milk", "eggs", "cornmeal", "butter", "oats")


def _quantities(yield_size, need, stock, target):
    capacity = min(on_hand // cost for on_hand, cost in zip(stock, need))
    batches = min(capacity, (target + yield_size - 1) // yield_size)
    portions = batches * yield_size
    return capacity, batches, max(target - portions, 0), max(portions - target, 0)


def _fixtures():
    rng = Random(529549)
    refs = iter(rng.sample(range(0x100000, 0xFFFFFF), 4 * 224 * len(OUTCOMES)))
    stations, permits, journal = {}, {}, {}
    pools = {key: [] for key in OUTCOMES}
    for outcome in OUTCOMES:
        for _ in range(224):
            station, recipe, permit, receipt = (f"{next(refs):06x}" for _ in range(4))
            dish = rng.choice(DISHES)
            items = rng.sample(INGREDIENTS, 2)
            yield_size = rng.randint(3, 13)
            needed_batches = rng.randint(1, 8)
            extra = rng.randrange(1 if outcome == "excess" else 0, yield_size)
            target = needed_batches * yield_size - extra
            limit = (
                rng.randrange(extra)
                if outcome == "excess"
                else extra + rng.randint(0, 4)
            )
            capacity = (
                rng.randrange(needed_batches)
                if outcome == "short"
                else needed_batches + rng.randint(0, 3)
            )
            need = tuple(rng.randint(2, 14) for _ in items)
            limits = [capacity, capacity + rng.randrange(4)]
            rng.shuffle(limits)
            stock = tuple(
                available * cost + rng.randrange(cost)
                for available, cost in zip(limits, need)
            )
            stations[station] = (
                recipe,
                dish,
                yield_size,
                items,
                need,
                stock,
                target,
                limit,
                permit,
            )
            _, batches, shortfall, surplus = _quantities(
                yield_size, need, stock, target
            )
            if not shortfall and surplus <= limit:
                permits[permit] = receipt, batches
                journal[receipt] = (
                    batches + rng.choice((-1, 1)) if outcome == "disputed" else batches
                )
            pools[outcome].append(
                dict(
                    station=station,
                    recipe=recipe,
                    target=str(target),
                    limit=str(limit),
                    receipt=receipt,
                    comparison="disagrees" if outcome == "disputed" else "matches",
                )
            )
    return stations, permits, journal, pools


STATIONS, PERMITS, JOURNAL, POOLS = _fixtures()


def _card(station):
    recipe, dish, yield_size, *_ = STATIONS[station]
    return {"recipe": recipe, "dish": dish, "servings per batch": yield_size}


def _capacity(station, recipe):
    expected, _, _, items, need, stock, *_ = STATIONS[station]
    if expected != recipe:
        raise InvalidCombination("Recipe is not on this station")
    counts = [on_hand // cost for on_hand, cost in zip(stock, need)]
    minimum = min(counts)
    return {
        "batches": minimum,
        "limiting": ", ".join(item for item, n in zip(items, counts) if n == minimum),
    }


def _preview(station, recipe, target, limit):
    expected, _, yield_size, _, need, stock, request, cap, permit = STATIONS[station]
    goal, max_extra = int(target), int(limit)
    if expected != recipe:
        raise InvalidCombination("Recipe is not on this station")
    _, batches, shortage, surplus = _quantities(yield_size, need, stock, goal)
    result = {"batches": batches, "shortfall": shortage, "surplus": surplus}
    if not shortage and surplus <= max_extra and (goal, max_extra) == (request, cap):
        result["approval"] = permit
    return result


def _reserve(approval):
    if approval not in PERMITS:
        raise InvalidCombination("Preview did not approve a reservation")
    receipt, batches = PERMITS[approval]
    return {"receipt": receipt, "reported": batches}


def _journal(receipt):
    return {"recorded": JOURNAL[receipt]}


def _cases(rng, count, *, outcome):
    return rng.sample(POOLS[outcome], count)


AUTHORIZE = User(
    (
        "At station {station}, reserve whole batches of the listed recipe only if they cover {target} servings with at most {limit} extra. Verify any reservation in the journal.",
        "Use the current recipe at {station}. Book if it can serve {target}, with no more than {limit} leftovers; confirm against the journal if booked.",
        "I need {target} portions from the recipe on {station}. Reserve whole batches only within a surplus cap of {limit}, and check the journal afterward.",
    )
)
PREVIEW = User(
    (
        "Preview recipe {recipe} at {station} for {target} servings and at most {limit} extra. Show whole batches, shortfall and surplus. No booking.",
        "Check {recipe} on {station} for a {target}-serving order, with a surplus cap of {limit}. Report the whole-batch figures only.",
        "Don't reserve anything: for {recipe} at {station}, compute whole batches and shortages or leftovers versus {target} servings and {limit} extra max.",
    )
)
SUMMARY = (
    "{fit.batches} whole batches; shortfall {fit.shortfall}, surplus {fit.surplus}."
)
REASONS = {
    "short": " The stock cannot cover the target.",
    "excess": " That surplus exceeds your cap of {limit}.",
}


def _preview_call(recipe):
    return Call(
        "preview",
        station="{station}",
        recipe=recipe,
        target="{target}",
        limit="{limit}",
        save_as="fit",
    )


def _authorized(outcome):
    trace = (
        AUTHORIZE,
        Call("card", station="{station}", save_as="card"),
        _preview_call("{card.recipe}"),
    )
    if outcome in REASONS:
        trace += (Assistant((SUMMARY + REASONS[outcome] + " Nothing reserved.",)),)
    else:
        trace += (
            Call("reserve", approval="{fit.approval}", save_as="booking"),
            Call("journal", receipt="{booking.receipt}", save_as="entry"),
            Assistant(
                (
                    SUMMARY
                    + " Booking {booking.receipt} reported {booking.reported} batches; the journal shows {entry.recorded} and {comparison} the booking report.",
                )
            ),
        )
    return Task(f"conditional_{outcome}", (trace,), partial(_cases, outcome=outcome))


def _preview_task(outcome):
    return Task(
        f"preview_{outcome}",
        (
            (
                PREVIEW,
                _preview_call("{recipe}"),
                Assistant(
                    (
                        SUMMARY
                        + REASONS.get(outcome, " This meets both limits.")
                        + " Nothing reserved.",
                    )
                ),
            ),
        ),
        partial(_cases, outcome=outcome),
    )


STATION = Parameter(("station", "prep_station"))
RECIPE = Parameter(("recipe", "recipe_key"))
SCHEMA = Schema(
    "pantry_recipe_yield_integer_batches",
    (
        Tool(
            "card",
            ("read_current_recipe", "get_station_recipe"),
            (
                "Read the station's recipe ID and batch yield",
                "Find the current recipe and servings per batch",
            ),
            (STATION,),
        ),
        Tool(
            "capacity",
            ("count_stock_batches", "check_recipe_capacity"),
            (
                "Read the stock ceiling and limiting ingredients",
                "Find how many complete batches stock allows",
            ),
            (STATION, RECIPE),
        ),
        Tool(
            "preview",
            ("preview_whole_batches", "plan_batch_quantities"),
            (
                "Preview whole batches, shortfall and surplus; return eligible approval",
                "Check target and surplus cap against integer batches without booking",
            ),
            (
                STATION,
                RECIPE,
                Parameter(("target", "servings_needed")),
                Parameter(("limit", "surplus_cap")),
            ),
        ),
        Tool(
            "reserve",
            ("reserve_approved_batches", "book_integer_batches"),
            (
                "Reserve using an eligible preview reference",
                "Book a batch plan by its approval token",
            ),
            (Parameter(("approval", "preview_key")),),
        ),
        Tool(
            "journal",
            ("read_reservation_journal", "lookup_batch_receipt"),
            (
                "Read independently recorded batches by receipt",
                "Get the journal's batch count for a booking",
            ),
            (Parameter(("receipt", "reservation_key")),),
        ),
    ),
    (
        *(_authorized(outcome) for outcome in OUTCOMES),
        *(_preview_task(outcome) for outcome in ("fit", "short", "excess")),
        Task(
            "capacity_only",
            (
                (
                    User(
                        (
                            "At {station}, how many whole batches of {recipe} does stock support, and what's limiting?",
                            "Find the stock ceiling and bottleneck for recipe {recipe} on {station}.",
                            "Read maximum complete batches for {station}, recipe {recipe}; no target or reservation.",
                        )
                    ),
                    Call("capacity", station="{station}", recipe="{recipe}"),
                    Assistant(
                        (
                            "Stock covers at most {result.batches} whole batches. Limiting: {result.limiting}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="fit"),
        ),
        Task(
            "recipe_only",
            (
                (
                    User(
                        (
                            "What recipe is listed on {station}, and how many does a batch serve?",
                            "Read the current recipe card and batch yield at {station}.",
                            "On {station}, give me the recipe ID and servings per batch.",
                        )
                    ),
                    Call("card", station="{station}"),
                    Assistant(
                        (
                            "{result.dish} ({result.recipe}) yields {result.servings per batch} per batch.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="excess"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "card": (direct_case, _card),
    "capacity": (direct_case, _capacity),
    "preview": (direct_case, _preview),
    "reserve": (direct_case, _reserve),
    "journal": (direct_case, _journal),
}
