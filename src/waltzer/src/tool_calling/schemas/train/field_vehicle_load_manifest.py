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


ITEMS = (
    "cones",
    "folding table",
    "gazebo",
    "water crate",
    "tool tote",
    "step stool",
    "mat roll",
)


def _cargo(run):
    rng = Random(f"cargo/{run}")
    items = rng.sample(ITEMS, 3)
    first_use = rng.sample(items, rng.choice((1, 1, 2)))
    entries = [
        f"{name}:{rng.randrange(10, 41, 5)}:{'first' if name in first_use else 'later'}"
        for name in items
    ]
    return {"load": ",".join(entries), "first": ",".join(first_use)}


def _bays(van):
    rng = Random(f"limits/{van}")
    return {"rear": rng.randrange(25, 56, 5), "deep": rng.randrange(25, 61, 5)}


def _gear(load):
    return [
        (name, int(kg), use)
        for name, kg, use in (entry.split(":") for entry in load.split(","))
    ]


def _weigh(load, payload):
    total = sum(kg for _, kg, _ in _gear(load))
    return {
        "kg": total,
        "spare": max(0, int(payload) - total),
        "over": max(0, total - int(payload)),
    }


def _allocate(load, rear, deep):
    gear = _gear(load)
    rear_limit, deep_limit = int(rear), int(deep)
    first_kg = sum(kg for _, kg, use in gear if use == "first")
    total = sum(kg for _, kg, _ in gear)
    reasons = []
    if first_kg > rear_limit:
        reasons.append(
            f"first-stop gear weighs {first_kg} kg; rear bay holds {rear} kg"
        )
    if total > rear_limit + deep_limit:
        reasons.append(
            f"total is {total} kg; bays hold {rear_limit + deep_limit} kg together"
        )
    if reasons:
        return {"finding": "; ".join(reasons)}
    choices = [("rear",) if use == "first" else ("deep", "rear") for _, _, use in gear]
    for placement in product(*choices):
        rear_kg = sum(kg for (_, kg, _), bay in zip(gear, placement) if bay == "rear")
        if rear_kg <= rear_limit and total - rear_kg <= deep_limit:
            packed = ", ".join(
                f"{name} in {bay}" for (name, _, _), bay in zip(gear, placement)
            )
            return {
                "finding": f"{packed} ({rear_kg} kg rear, {total - rear_kg} kg deep)"
            }
    return {
        "finding": "no split fits the bay limits with first-stop gear in the rear; items cannot be divided"
    }


def _audit(run, first):
    # The dock scan is an observed placement, independent of the crew's first-use list.
    rng = Random(f"dock/{run}")
    names = [name for name, _, _ in _gear(_cargo(run)["load"])]
    scan = {name: rng.choice(("rear", "rear", "deep", "not scanned")) for name in names}
    observed = ", ".join(
        f"{name}: {scan.get(name, 'not scanned')}" for name in first.split(",")
    )
    return {
        "observed": observed,
        "finding": "all reachable"
        if all(scan.get(name) == "rear" for name in first.split(","))
        else "not all confirmed reachable",
    }


def _cases(rng, count):
    for _ in range(count):
        run = f"L{rng.randrange(100, 1000)}"
        van = f"V{rng.randrange(10, 70)}"
        yield {
            "run": run,
            "van": van,
            "payload": str(rng.randrange(45, 126, 5)),
            **_cargo(run),
        }


VAN = Parameter(("van", "vehicle_id"))
RUN = Parameter(("run", "load_ticket"))
LOAD = Parameter(("load", "cargo_rows"))

MANIFEST = User(
    (
        "What's on load ticket {run}, and which items are for the first stop? I'm not asking you to place anything yet.",
        "Read the requested cargo for {run}. I need masses and first-stop use before picking a van.",
        "Pull the gear list for {run} as written. Show which items the crew needs first; don't assign bays.",
    )
)
BAYS = User(
    (
        "I haven't picked a load. What are the rear and deep bay limits on {van}, in kg?",
        "Before I decide what goes where, check the two bay ratings for {van}.",
        "Look up how much each bay in {van} can hold. Please don't create a loading plan.",
    )
)
WEIGHT = User(
    (
        "Ticket {run} has {load} (item:kg:use). Check only total payload against {payload} kg; ignore bay access.",
        "Would {load} fit a {payload} kg payload cap by weight alone? Each row is item:kg:use; don't place gear.",
        "For {run}, add up the kg in {load} (item:kg:use) and compare with the overall {payload} kg limit, regardless of stop order.",
    )
)
PLAN = User(
    (
        "Work out a loading layout for {run} in {van}. Check the manifest and bay limits; first-stop items must be in the rear bay. If it won't fit, explain why.",
        "How should we pack {van} for {run}? Use the ticket and both capacities. Keep first-stop gear reachable in the rear and don't split items.",
        "Draft a bay allocation for {run} aboard {van}. Use its actual bay ratings and put all first-stop items at the rear; tell me if there's no legal split.",
    )
)
AUDIT = User(
    (
        "The crew needs {first} (comma-separated) from the rear at the first stop. Verify against the dock scan of {run}, not the load plan.",
        "For {run}, are these first-stop items actually in the rear: {first}? Use the dock's scan, not an allocation.",
        "Check the observed placement of {first} on {run}. We can reach only the rear bay at the first stop.",
    )
)


SCHEMA = Schema(
    id="field_vehicle_load_manifest",
    offer_all_tools=True,
    tools=(
        Tool(
            "cargo",
            ("read_load_ticket", "requested_gear"),
            (
                "Read cargo as item:kg:first/later rows.",
                "Fetch requested items, weights and first-stop needs.",
            ),
            (RUN,),
        ),
        Tool(
            "bays",
            ("van_bay_ratings", "read_cargo_limits"),
            (
                "Read rear and deep bay capacities in kg.",
                "Find per-bay weight ratings for a van.",
            ),
            (VAN,),
        ),
        Tool(
            "weigh",
            ("check_total_payload", "compare_cargo_weight"),
            (
                "Compare total cargo kg with a single payload limit.",
                "Sum item weights without assigning bays.",
            ),
            (LOAD, Parameter(("payload", "vehicle_kg_limit"))),
        ),
        Tool(
            "allocate",
            ("draft_bay_layout", "allocate_crew_gear"),
            (
                "Fit intact items to bays with first-stop gear in rear.",
                "Propose a capacity and access compliant load or explain failure.",
            ),
            (LOAD, Parameter(("rear", "rear_kg")), Parameter(("deep", "deep_kg"))),
        ),
        Tool(
            "audit",
            ("check_dock_placement", "verify_rear_access"),
            (
                "Check requested first-stop items against the dock scan.",
                "Read observed bay placement, not the loading plan.",
            ),
            (RUN, Parameter(("first", "first_stop_items"))),
        ),
    ),
    tasks=(
        Task(
            "ticket_contents",
            (
                (
                    MANIFEST,
                    Call("cargo", run="{run}"),
                    Assistant(("Requested gear (item:kg:use): {result.load}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "rated_capacity",
            (
                (
                    BAYS,
                    Call("bays", van="{van}"),
                    Assistant(
                        (
                            "{van} is rated for {result.rear} kg rear and {result.deep} kg deep.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "payload_only",
            (
                (
                    WEIGHT,
                    Call("weigh", load="{load}", payload="{payload}"),
                    Assistant(
                        (
                            "{result.kg} kg total: {result.over} kg over, {result.spare} kg spare.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "layout_draft",
            (
                (
                    PLAN,
                    Call("cargo", save_as="ticket", run="{run}"),
                    Call("bays", save_as="limits", van="{van}"),
                    Call(
                        "allocate",
                        load="{ticket.load}",
                        rear="{limits.rear}",
                        deep="{limits.deep}",
                    ),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "dock_readback",
            (
                (
                    AUDIT,
                    Call("audit", run="{run}", first="{first}"),
                    Assistant(
                        (
                            "Dock scan: {result.observed}. First-stop gear is {result.finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "cargo": (direct_case, _cargo),
    "bays": (direct_case, _bays),
    "weigh": (direct_case, _weigh),
    "allocate": (direct_case, _allocate),
    "audit": (direct_case, _audit),
}
