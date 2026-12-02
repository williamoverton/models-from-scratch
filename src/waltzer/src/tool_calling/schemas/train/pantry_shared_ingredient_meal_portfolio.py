"""Compare meal portfolios against one shared stock snapshot."""

from functools import partial
from itertools import combinations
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

MEALS = ("Pilaf", "Soup", "Fritters", "Stew", "Wraps", "Salad", "Bake", "Bowls")
OUTCOMES = ("fit", "blocked", "split", "disputed")


def _joint_sets(meals, stock):
    return [
        group
        for size in range(1, len(meals) + 1)
        for group in combinations(meals, size)
        if all(sum(meals[m][i] for m in group) <= stock[i] for i in range(len(stock)))
    ]


def _fixtures():
    rng = Random(480521)
    refs = iter(rng.sample(range(0x100000, 0xFFFFFF), 5 * 224 * len(OUTCOMES)))
    boards, approvals, ledger = {}, {}, {}
    pools = {key: [] for key in OUTCOMES}
    for outcome in OUTCOMES:
        for _ in range(224):
            board, saved, other, permit, receipt = (
                f"{next(refs):06x}" for _ in range(5)
            )
            names = rng.sample(MEALS, 3)
            items = rng.sample(("beans", "rice", "oats", "lentils", "corn", "peas"), 2)
            meals = {name: tuple(rng.randint(3, 17) for _ in items) for name in names}
            preferred, alternative = tuple(names[:2]), tuple(names[1:])
            needed = tuple(sum(meals[m][i] for m in preferred) for i in range(2))
            if outcome in {"fit", "disputed"}:
                stock = tuple(n + rng.randint(0, 8) for n in needed)
            else:
                max_single = tuple(
                    max(meals[m][i] for m in preferred) for i in range(2)
                )
                cut = rng.randrange(2)
                stock = list(needed)
                stock[cut] = (
                    rng.randint(0, max_single[cut] - 1)
                    if outcome == "blocked"
                    else rng.randint(max_single[cut], needed[cut] - 1)
                )
            by_id = {saved: preferred, other: alternative}
            boards[board] = meals, items, stock, saved, by_id, permit
            if outcome in {"fit", "disputed"}:
                approvals[permit] = receipt, preferred
                ledger[receipt] = alternative if outcome == "disputed" else preferred
            else:
                ledger[receipt] = alternative
            pools[outcome].append(
                dict(
                    board=board,
                    portfolio=saved,
                    receipt=receipt,
                    comparison="does not match" if outcome == "disputed" else "matches",
                )
            )
    return boards, approvals, ledger, pools


BOARDS, APPROVALS, LEDGER, POOLS = _fixtures()


def _meal_list(group):
    return " + ".join(group)


def _preference(board):
    _, _, _, preferred, portfolios, _ = BOARDS[board]
    return {"id": preferred, "meals": _meal_list(portfolios[preferred])}


def _stock(board):
    _, items, quantities, _, _, _ = BOARDS[board]
    return {
        "stock": ", ".join(
            f"{item} {amount}" for item, amount in zip(items, quantities)
        )
    }


def _preview(board, portfolio):
    meals, _, stock, preferred, portfolios, permit = BOARDS[board]
    chosen = portfolios[portfolio]
    feasible = _joint_sets(meals, stock)
    if chosen in feasible:
        result = {"fit": "fits jointly", "meals": _meal_list(chosen)}
        if portfolio == preferred:
            result["approval"] = permit
        return result
    maximal = [
        group
        for group in feasible
        if not any(set(group) < set(other) for other in feasible)
    ]
    return {
        "fit": "does not fit jointly",
        "meals": _meal_list(chosen),
        "options": "; ".join(map(_meal_list, maximal)) or "none",
    }


def _save(approval):
    if approval not in APPROVALS:
        raise InvalidCombination("Preview is not eligible to save")
    receipt, meals = APPROVALS[approval]
    return {"receipt": receipt, "reported": _meal_list(meals)}


def _audit(receipt):
    return {"recorded": _meal_list(LEDGER[receipt])}


def _cases(rng, count, *, outcome):
    return rng.sample(POOLS[outcome], count)


AUTHORIZE = User(
    (
        "Use the preferred portfolio on board {board}. Save it only if it fits together, then check the ledger. If it won't fit, ask what to prioritize.",
        "For {board}, save my preferred meal set only if shared stock covers it. Compare the ledger after saving; otherwise ask my priority.",
        "On board {board}, check the preferred set together. File and verify it if it fits; if not, ask which meals matter most.",
    )
)
PREVIEW = User(
    (
        "Will portfolio {portfolio} on {board} fit as a set? Preview only; show maximal alternatives if it won't.",
        "On {board}, check {portfolio} against the shared ingredients, without saving. If short, show the largest-by-inclusion feasible options.",
        "Preview meal set {portfolio} on board {board}. If it's too much, list the feasible sets that can't take another meal. No changes.",
    )
)


def _authorized(outcome):
    trace = (
        AUTHORIZE,
        Call("preference", board="{board}", save_as="choice"),
        Call("preview", board="{board}", portfolio="{choice.id}", save_as="fit"),
    )
    if outcome in {"fit", "disputed"}:
        trace += (
            Call("save", approval="{fit.approval}", save_as="saved"),
            Call("audit", receipt="{saved.receipt}", save_as="entry"),
            Assistant(
                (
                    "Save {saved.receipt} reported {saved.reported}. The ledger shows {entry.recorded}; it {comparison} the save report.",
                )
            ),
        )
    else:
        trace += (
            Assistant(
                (
                    "I saved nothing. {fit.meals} won't fit together. Maximal available sets: {fit.options}. Which meal or set should I prioritize?",
                )
            ),
        )
    return Task(f"conditional_{outcome}", (trace,), partial(_cases, outcome=outcome))


def _preview_task(outcome, reply):
    return Task(
        f"preview_{outcome}",
        (
            (
                PREVIEW,
                Call("preview", board="{board}", portfolio="{portfolio}"),
                Assistant((reply,)),
            ),
        ),
        partial(_cases, outcome=outcome),
    )


BOARD = Parameter(("board", "pantry_sheet"))
PORTFOLIO = Parameter(("portfolio", "meal_set"))
APPROVAL = Parameter(("approval", "fit_reference"))
RECEIPT = Parameter(("receipt", "ledger_key"))
SCHEMA = Schema(
    "pantry_shared_ingredient_meal_portfolio",
    (
        Tool(
            "preference",
            ("get_preferred_set", "read_board_choice"),
            (
                "Read the preferred set and its ID",
                "Find a board's preferred meal portfolio",
            ),
            (BOARD,),
        ),
        Tool(
            "stock",
            ("read_board_stock", "list_pantry_amounts"),
            (
                "Read available ingredients without planning",
                "List pantry quantities on a board",
            ),
            (BOARD,),
        ),
        Tool(
            "preview",
            ("check_joint_meals", "preview_shared_stock"),
            (
                "Test one set against shared stock; return maximal alternatives or save approval",
                "Preview joint fit without writing; list maximal fallback sets or give save reference",
            ),
            (BOARD, PORTFOLIO),
        ),
        Tool(
            "save",
            ("file_meal_portfolio", "save_fitted_set"),
            (
                "Save only with preview approval",
                "File an eligible set from its fit reference",
            ),
            (APPROVAL,),
        ),
        Tool(
            "audit",
            ("read_meal_ledger", "inspect_portfolio_entry"),
            (
                "Read the recorded set by receipt",
                "Look up a saved portfolio ledger entry",
            ),
            (RECEIPT,),
        ),
    ),
    (
        *(_authorized(outcome) for outcome in OUTCOMES),
        _preview_task("fit", "{result.meals} fits together. I didn't save it."),
        _preview_task(
            "split",
            "{result.meals} won't fit as a set. Maximal alternatives: {result.options}. Nothing saved.",
        ),
        Task(
            "stock_only",
            (
                (
                    User(
                        (
                            "Read the ingredient balances on {board}.",
                            "What stock does board {board} show?",
                            "List what's on hand in {board}; don't plan meals yet.",
                        )
                    ),
                    Call("stock", board="{board}"),
                    Assistant(("On hand: {result.stock}.",)),
                ),
            ),
            partial(_cases, outcome="split"),
        ),
        Task(
            "ledger_only",
            (
                (
                    User(
                        (
                            "What set is recorded under {receipt}?",
                            "Look up meal ledger entry {receipt}.",
                            "Read back the filed portfolio for receipt {receipt}.",
                        )
                    ),
                    Call("audit", receipt="{receipt}"),
                    Assistant(("The ledger shows {result.recorded}.",)),
                ),
            ),
            partial(_cases, outcome="disputed"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "preference": (direct_case, _preference),
    "stock": (direct_case, _stock),
    "preview": (direct_case, _preview),
    "save": (direct_case, _save),
    "audit": (direct_case, _audit),
}
