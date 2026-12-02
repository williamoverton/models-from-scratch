"""Compare exact donor, stocktake, and historic-photo sets without merging them."""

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


def _fixtures():
    rng = Random(97158)
    refs = iter(rng.sample(range(1000, 9999), 280 * 7))
    sets, recounts = {}, {}
    for _ in range(280):
        collection, ticket, frame = (f"{kind}{next(refs)}" for kind in "ERF")
        samples = tuple(f"S{next(refs)}" for _ in range(4))
        intent = frozenset(rng.sample(samples, rng.choice((1, 2, 2, 3))))
        stock, pictured, counted = (
            frozenset(
                item for item in samples if rng.randrange(4) < 2 + (item in intent)
            )
            for _ in range(3)
        )
        year = rng.randrange(1963, 2002)
        sets[collection] = (intent, stock, pictured, f"{frame}/{year}", ticket)
        recounts[ticket] = (collection, counted if rng.randrange(6) else None)
    return sets, recounts


SETS, RECOUNTS = _fixtures()


def _items(items):
    return ", ".join(sorted(items)) or "none"


def _donor(collection):
    return {"intended": _items(SETS[collection][0])}


def _inventory(collection):
    return {"inventoried": _items(SETS[collection][1])}


def _photo(collection):
    _, _, pictured, frame, _ = SETS[collection]
    return {"frame": frame, "pictured": _items(pictured)}


def _compare(collection):
    intent, stock, pictured, frame, ticket = SETS[collection]
    agreeing = [
        label
        for left, right, label in (
            (intent, stock, "donor/inventory"),
            (intent, pictured, "donor/photo"),
            (stock, pictured, "inventory/photo"),
        )
        if left == right
    ]
    return {
        "intended": _items(intent),
        "inventoried": _items(stock),
        "pictured": _items(pictured),
        "frame": frame,
        "matches": ", ".join(agreeing) or "no pairs",
        "recount": ticket,
    }


def _recount(ticket):
    collection, counted = RECOUNTS[ticket]
    stock = SETS[collection][1]
    if counted is None:
        return {"finding": "No completed recount; inventory not verified."}
    if counted == stock:
        return {"finding": "Independent recount matches inventory."}
    return {
        "finding": f"Recount differs: only on floor {_items(counted - stock)}; only in inventory {_items(stock - counted)}."
    }


def _cases(rng, count):
    for collection in rng.sample(tuple(SETS), count):
        yield {"collection": collection}


def _task(task_id, prompts, reply, *calls):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


COLLECTION = Parameter(("collection", "exhibit_set"))
COMPARE = Call("compare", collection="{collection}")
SETS_REPLY = "Donor: {result.intended}; inventory: {result.inventoried}; photo {result.frame}: {result.pictured}."
SCHEMA = Schema(
    id="loom_exhibit_sample_set_intended_vs_observed",
    tools=(
        Tool(
            "donor",
            ("read_donor_list", "get_intended_samples"),
            (
                "Return the exact list on the donor's exhibit note.",
                "Read intended membership, not observed stock.",
            ),
            (COLLECTION,),
        ),
        Tool(
            "stock",
            ("read_sample_inventory", "get_stocktake_set"),
            (
                "Read exact recorded inventory membership.",
                "Find the exhibit set as logged at stocktake.",
            ),
            (COLLECTION,),
        ),
        Tool(
            "photo",
            ("read_historic_frame", "get_pictured_samples"),
            (
                "List samples identified in the historic photo.",
                "Read the dated photo roster, not current inventory.",
            ),
            (COLLECTION,),
        ),
        Tool(
            "compare",
            ("compare_exhibit_sets", "align_three_sample_lists"),
            (
                "Compare donor, inventory and photo memberships without unioning them.",
                "Return all three exact sets and the independent recount reference.",
            ),
            (COLLECTION,),
        ),
        Tool(
            "recount",
            ("check_sample_recount", "compare_floor_tally"),
            (
                "Check inventory against an independent floor tally by recount reference.",
                "Report discrepancies or agreement using the linked recount.",
            ),
            (Parameter(("ticket", "recount_ref")),),
        ),
    ),
    tasks=(
        _task(
            "compare",
            (
                "Compare the donor list, inventory and historic photo for {collection}. Keep the exact sets separate.",
                "Which lists agree for {collection}: donor intent, stocktake, pictured pieces? Show all three.",
                "For {collection}, give the three rosters side by side; don't substitute one source for another.",
            ),
            f"{SETS_REPLY} Exact matches: {{result.matches}}.",
            COMPARE,
        ),
        _task(
            "verify_inventory",
            (
                "Compare all three lists for {collection} and verify inventory with the independent recount.",
                "For {collection}, keep donor, stock and photo rosters separate, then check the floor tally.",
                "Show the three exact sets for {collection}. Does the separate recount back up stocktake?",
            ),
            f"{SETS_REPLY} Exact matches: {{result.matches}}. {{check.finding}}",
            COMPARE,
            Call("recount", save_as="check", ticket="{result.recount}"),
        ),
        _task(
            "intent",
            (
                "What did the donor ask to include in {collection}? I don't need the stock or photo list.",
                "Pull the intended membership of {collection} from the donor note only.",
                "Give me the donor's exact list for {collection}; not what was found later.",
            ),
            "Donor intent: {result.intended}.",
            Call("donor", collection="{collection}"),
        ),
        _task(
            "inventory",
            (
                "Before anyone suggests correcting {collection}, read the inventory. We don't have a confirmed change.",
                "I have no verified additions for {collection}. What exactly is on the stocktake list as it stands?",
                "Only show the recorded stock of {collection}; don't reconcile it or edit membership.",
            ),
            "Recorded stock: {result.inventoried}. No changes made.",
            Call("stock", collection="{collection}"),
        ),
        _task(
            "photo",
            (
                "Which samples are actually visible in the historic photo for {collection}?",
                "Get the old image's exact roster for {collection}, not the donor's plan.",
                "List the pieces identified in the dated frame of {collection}; no current-stock inference.",
            ),
            "Photo {result.frame}: {result.pictured}.",
            Call("photo", collection="{collection}"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "donor": (direct_case, _donor),
    "stock": (direct_case, _inventory),
    "photo": (direct_case, _photo),
    "compare": (direct_case, _compare),
    "recount": (direct_case, _recount),
}
