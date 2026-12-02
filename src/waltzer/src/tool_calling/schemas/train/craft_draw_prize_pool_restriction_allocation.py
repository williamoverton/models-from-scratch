"""Plan prize stock for a fictional free event without assigning it to people."""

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

_CATEGORIES = ("paper", "fiber", "clay")
_PRIZES = ("cards", "thread", "tiles", "brushes", "stamps", "ribbon")


def _fixtures():
    rng = Random(431701)
    codes = iter(rng.sample(range(1000, 10000), 1600))
    for _ in range(400):
        event, stock, rules, proposal = (f"{next(codes)}" for _ in range(4))
        stock_rows = dict(
            zip(rng.sample(_PRIZES, 4), (rng.randint(1, 2) for _ in range(4)))
        )
        caps = {category: rng.randint(1, 4) for category in _CATEGORIES}
        permitted = {
            item: tuple(rng.sample(_CATEGORIES, rng.randint(1, 3)))
            for item in stock_rows
        }
        units = [item for item, qty in stock_rows.items() for _ in range(qty)]
        # The pencilled split is either an unvetted draft or an organizer's first pass.
        if rng.randrange(3) == 0:
            split = tuple(rng.choices((*_CATEGORIES, "hold"), k=len(units)))
        else:
            remaining = caps.copy()
            placements = []
            for item in units:
                options = [cat for cat in permitted[item] if remaining[cat]]
                category = (
                    rng.choice(options) if options and rng.randrange(6) else "hold"
                )
                if category != "hold":
                    remaining[category] -= 1
                placements.append(category)
            split = tuple(placements)
        yield event, stock, rules, proposal, stock_rows, caps, permitted, split


_EVENTS = {}
_STOCK = {}
_RULES = {}
_PROPOSALS = {}
for (
    _event,
    _stock,
    _rules,
    _proposal,
    _counts,
    _caps,
    _permitted,
    _split,
) in _fixtures():
    _EVENTS[_event] = {"stock": _stock, "rules": _rules, "proposal": _proposal}
    _STOCK[_stock] = _counts
    _RULES[_rules] = _caps, _permitted
    _PROPOSALS[_proposal] = _stock, _rules, _split


def _quantities(mapping):
    return ", ".join(f"{name} {qty}" for name, qty in mapping.items())


def _units(stock):
    return [item for item, qty in _STOCK[stock].items() for _ in range(qty)]


def _best(units, caps, permitted):
    best = -1
    plans = []
    for plan in product(*(permitted[item] + ("hold",) for item in units)):
        counts = [plan.count(category) for category in caps]
        filled = sum(counts)
        if filled < best or any(n > cap for n, cap in zip(counts, caps.values())):
            continue
        if filled > best:
            best, plans = filled, []
        plans.append(plan)
    return best, plans


def _split_text(units, plan):
    return "; ".join(
        f"{item}: {'/'.join(cat for unit, cat in zip(units, plan) if unit == item)}"
        for item in dict.fromkeys(units)
    )


def _stock_index(event):
    refs = _EVENTS[event]
    return {**refs, "on_hand": _quantities(_STOCK[refs["stock"]])}


def _restrictions(rules):
    caps, permitted = _RULES[rules]
    return {
        "slots": _quantities(caps),
        "allowed": "; ".join(
            f"{item}: {'/'.join(cats)}" for item, cats in permitted.items()
        ),
    }


def _plan(stock, rules):
    units = _units(stock)
    caps, permitted = _RULES[rules]
    fill, plans = _best(units, caps, permitted)
    plan = plans[0]
    short = {category: cap - plan.count(category) for category, cap in caps.items()}
    return {
        "plan": _split_text(units, plan),
        "short": _quantities(short),
        "fill": fill,
        "open": sum(caps.values()) - fill,
    }


def _alternatives(stock, rules, prize):
    units = _units(stock)
    caps, permitted = _RULES[rules]
    fill, plans = _best(units, caps, permitted)
    categories = {
        cat for plan in plans for item, cat in zip(units, plan) if item == prize
    }
    return {"places": "/".join(sorted(categories)) or "none", "fill": fill}


def _review(proposal):
    stock, rules, split = _PROPOSALS[proposal]
    units = _units(stock)
    caps, permitted = _RULES[rules]
    maximum, _ = _best(units, caps, permitted)
    violations = [
        f"{item} to {category}"
        for item, category in zip(units, split)
        if category != "hold" and category not in permitted[item]
    ]
    violations.extend(
        f"{cat} over cap" for cat, cap in caps.items() if split.count(cat) > cap
    )
    filled = len(units) - split.count("hold")
    verdict = (
        "not permitted: " + ", ".join(dict.fromkeys(violations))
        if violations
        else "permitted but leaves avoidable gaps"
        if filled < maximum
        else "permitted and fills as many slots as possible"
    )
    return {"proposal": _split_text(units, split), "verdict": verdict}


def _cases(rng, count):
    for event in rng.sample(tuple(_EVENTS), count):
        refs = _EVENTS[event]
        yield {
            "event": event,
            **refs,
            "prize": rng.choice(tuple(_STOCK[refs["stock"]])),
        }


EVENT = Parameter(("event", "fair_ref"))
STOCK = Parameter(("stock", "stock_sheet"))
RULES = Parameter(("rules", "category_sheet"))
PROPOSAL = Parameter(("proposal", "pencil_plan"))
PRIZE = Parameter(("prize", "stock_item"))
INDEX = Call("stock", event="{event}", save_as="files")

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("stock", _stock_index),
        ("rules", _restrictions),
        ("allocate", _plan),
        ("alternatives", _alternatives),
        ("review", _review),
    )
}
SCHEMA = Schema(
    "craft_draw_prize_pool_restriction_allocation",
    (
        Tool(
            "stock",
            ("read_prize_stock", "find_free_draw_sheets"),
            (
                "Read on-hand prize counts and planning sheet refs for a free event.",
                "Find stock counts and linked papers.",
            ),
            (EVENT,),
        ),
        Tool(
            "rules",
            ("read_prize_restrictions", "inspect_category_caps"),
            (
                "Read category slot caps and allowed prize types.",
                "Show the category restriction sheet.",
            ),
            (RULES,),
        ),
        Tool(
            "allocate",
            ("plan_category_stock", "maximize_prize_coverage"),
            (
                "Find a permitted split with maximum filled slots; report shortages.",
                "Fit stock to category limits, not people.",
            ),
            (STOCK, RULES),
        ),
        Tool(
            "alternatives",
            ("find_prize_category_options", "list_optimal_item_destinations"),
            (
                "Find where any unit of one prize can go in a maximum-fill plan.",
                "List item destinations (including hold) at full achievable coverage.",
            ),
            (STOCK, RULES, PRIZE),
        ),
        Tool(
            "review",
            ("audit_pencil_split", "check_proposed_prize_allocation"),
            (
                "Check the written proposal independently against stock and rules.",
                "Flag forbidden or avoidably incomplete proposed splits.",
            ),
            (PROPOSAL,),
        ),
    ),
    (
        Task(
            "inventory_only",
            (
                (
                    User(
                        (
                            "For free fair {event}, all I know is that someone wants the prizes moved. What stock is on hand? No changes.",
                            "We have no destination or permission to move prizes at free fair {event}. Just read me the stock count.",
                            "What is in stock for free event {event}? There isn't an approved split yet.",
                        )
                    ),
                    INDEX,
                    Assistant(
                        (
                            "On hand: {files.on_hand}. No stock or category assignments changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_category_limits",
            (
                (
                    User(
                        (
                            "Read restriction sheet {rules} for our free craft draw: what fits where, and how many slots per category?",
                            "What does sheet {rules} say about prize types and the category caps? Don't make a plan.",
                            "I'm checking the rules for the free event. Give me allowed destinations and slot counts from {rules}.",
                        )
                    ),
                    Call("rules", rules="{rules}"),
                    Assistant(("Slots: {result.slots}. Allowed: {result.allowed}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "maximize_coverage",
            (
                (
                    User(
                        (
                            "Find the best stock split for free fair {event}. Use its linked stock and restriction sheets; tell me what remains short. No draw.",
                            "For free event {event}, fill as many category slots as the linked sheets allow, on paper only. What's short?",
                            "Can you plan a maximum-fill prize allocation from the filed stock and rules for free fair {event}? List the unfilled slots too.",
                        )
                    ),
                    INDEX,
                    Call("allocate", stock="{files.stock}", rules="{files.rules}"),
                    Assistant(
                        (
                            "One plan: {result.plan}. It fills {result.fill}; shortages by category: {result.short} ({result.open} total). Hold means unassigned stock.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "prize_alternatives",
            (
                (
                    User(
                        (
                            "For stock {stock} and rules {rules}, where could at least one unit of {prize} go without giving up any filled slots? Include hold if possible.",
                            "What are the destinations for any {prize} in a maximum-fill plan? Stock {stock}, restrictions {rules}; count holding as an option.",
                            "Use sheet {stock} and restrictions {rules}. Show the possible places for one unit of {prize}, even unassigned, at best coverage.",
                        )
                    ),
                    Call(
                        "alternatives",
                        stock="{stock}",
                        rules="{rules}",
                        prize="{prize}",
                    ),
                    Assistant(
                        (
                            "Possible destinations: {result.places}, at {result.fill} filled slots. Hold means not allocated.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_existing_proposal",
            (
                (
                    User(
                        (
                            "Check pencil split {proposal} for the free fair. Does it obey its filed constraints and fill as many slots as it could?",
                            "Audit the existing prize split in {proposal}, not a new plan. Is it permitted and is there avoidable shortfall?",
                            "Look over proposal {proposal} against its own stock and rules. Tell me whether to trust it as a maximum-fill split.",
                        )
                    ),
                    Call("review", proposal="{proposal}"),
                    Assistant(
                        (
                            "Written split: {result.proposal}. Finding: {result.verdict}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
