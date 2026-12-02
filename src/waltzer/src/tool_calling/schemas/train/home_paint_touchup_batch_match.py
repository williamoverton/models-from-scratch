"""Compare paint records without treating a batch match as a visual match."""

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


def _paint_cases(rng, count, *, agrees=True):
    for _ in range(count):
        surface = rng.choice(
            ("reading nook", "east landing", "guest room", "front hall")
        )
        product, other_product = rng.sample(("Aster", "Harbor", "Pebble", "Meadow"), 2)
        finishes = ("matte", "eggshell", "satin")
        finish = rng.choice(finishes)
        other_finish = rng.choice(tuple(value for value in finishes if value != finish))
        first, second = rng.sample(range(100, 999), 2)
        batch, alternate = f"L{first}", f"L{second}"
        dimension = rng.choice(("finish", "batch", "product"))
        can_product = (
            other_product if not agrees and dimension == "product" else product
        )
        can_finish = other_finish if not agrees and dimension == "finish" else finish
        can_batch = alternate if not agrees and dimension == "batch" else batch
        yield {
            "surface": surface,
            "finish": finish,
            "can_finish": can_finish,
            "wall_record": f"{product}, {finish}, batch {batch}",
            "partial_record": f"{product}, {finish}, batch not logged",
            "label": f"{can_product} {can_finish} (lot {can_batch})",
            "sample": rng.choice(("paint chip", "dry sample card", "saved offcut")),
        }


def _different_cases(rng, count):
    yield from _paint_cases(rng, count, agrees=False)


def _read_wall(record):
    product, finish, batch = record.split(", ")
    return {"wall_key": f"{product} / {finish} / {batch.removeprefix('batch ')}"}


def _read_can(label):
    product, finish, _, batch = label.removesuffix(")").split()
    return {"label_key": f"{product} / {finish} / {batch}"}


def _compare_finish(wall_finish, can_finish):
    return {
        "conclusion": "The stated finishes match."
        if wall_finish == can_finish
        else "The stated finishes differ."
    }


def _compare_records(wall_key, label_key):
    left = wall_key.split(" / ")
    right = label_key.split(" / ")
    differences = [
        name
        for name, old, new in zip(("product", "finish", "batch"), left, right)
        if old != new
    ]
    return {"different": ", ".join(differences) if differences else "none"}


def _suggest_comparison(surface, sample):
    return {
        "suggestion": f"Hold the {sample} beside the {surface} wall in the room's usual light. Compare color and sheen without applying anything."
    }


def _p(name, alias):
    return Parameter((name, alias))


TOOLS = (
    Tool(
        "wall",
        ("read_wall_paint_record", "extract_wall_spec"),
        (
            "Extract paint details from the wall's past record.",
            "Read product, finish and batch recorded for the wall.",
        ),
        (_p("record", "wall_entry"),),
    ),
    Tool(
        "can",
        ("read_spare_can_label", "extract_can_key"),
        (
            "Read the spare can's product, finish and batch label.",
            "Extract the identity printed on a spare paint can.",
        ),
        (_p("label", "can_copy"),),
    ),
    Tool(
        "finish",
        ("compare_paint_sheen", "check_finish_names"),
        (
            "Compare two stated paint finishes only.",
            "Check whether the two finish labels agree.",
        ),
        (_p("wall_finish", "installed_sheen"), _p("can_finish", "spare_sheen")),
    ),
    Tool(
        "compare",
        ("compare_paint_records", "check_paint_batch_match"),
        (
            "Compare completed wall and can identity readings.",
            "List product, finish, or batch differences between records.",
        ),
        (_p("wall_key", "wall_identity"), _p("label_key", "can_identity")),
    ),
    Tool(
        "suggest",
        ("suggest_dry_comparison", "plan_visual_paint_check"),
        (
            "Suggest a visual comparison using a dry sample.",
            "Describe a way to compare without painting the wall.",
        ),
        (_p("surface", "wall_area"), _p("sample", "comparison_piece")),
    ),
)

MATCH = User(
    (
        "Check product, finish and batch for {surface}. Wall record: {wall_record}. Can: {label}. If they differ, suggest a dry comparison using my {sample}.",
        "Does the spare can ({label}) match all three fields of the {surface} record ({wall_record})? If something differs, tell me how to compare with the {sample} without applying paint.",
        "Compare the {surface} paint record {wall_record} and spare label {label}. On a mismatch, suggest a non-destructive check with my {sample}.",
    )
)
WALL = Call("wall", record="{wall_record}", save_as="wall")
CAN = Call("can", label="{label}", save_as="can")
COMPARE = Call(
    "compare", wall_key="{wall.wall_key}", label_key="{can.label_key}", save_as="match"
)
SUGGEST = Call("suggest", surface="{surface}", sample="{sample}")

SCHEMA = Schema(
    "home_paint_touchup_batch_match",
    TOOLS,
    (
        Task(
            "finish_only",
            (
                (
                    User(
                        (
                            "The {surface} wall says {finish}; the spare says {can_finish}. Do the finishes match? Ignore batch.",
                            "Just compare sheen for {surface}: wall {finish}, can {can_finish}.",
                            "Is {can_finish} the same stated finish as {finish} on the {surface} wall?",
                        )
                    ),
                    Call("finish", wall_finish="{finish}", can_finish="{can_finish}"),
                    Assistant(
                        (
                            "{result.conclusion} This doesn't establish a color or batch match.",
                        )
                    ),
                ),
            ),
            _different_cases,
        ),
        Task(
            "can_inventory",
            (
                (
                    User(
                        (
                            "What product, finish and batch are printed on this spare can? Label: {label}.",
                            "Read the can label {label}; I only want the inventory details, not a match decision.",
                            "Extract the three paint fields from this spare label: {label}.",
                        )
                    ),
                    CAN,
                    Assistant(("Product / finish / batch: {can.label_key}.",)),
                ),
            ),
            _paint_cases,
        ),
        Task(
            "missing_wall_batch",
            (
                (
                    User(
                        (
                            "Can you confirm the spare ({label}) is the original batch for {surface}? Wall record: {partial_record}.",
                            "Before I call this an exact batch match, check what the {surface} record actually says: {partial_record}. Spare label: {label}.",
                            "Is there enough in the {surface} wall note ({partial_record}) to verify that batch against {label}?",
                        )
                    ),
                    Call("wall", record="{partial_record}", save_as="wall"),
                    Assistant(
                        (
                            "The wall key ({wall.wall_key}) has no batch. The spare label can't establish what was used on the wall.",
                        )
                    ),
                ),
            ),
            _paint_cases,
        ),
        Task(
            "matching_records",
            (
                (
                    MATCH,
                    WALL,
                    CAN,
                    COMPARE,
                    Assistant(
                        (
                            "Product, finish and batch match on paper (differences: {match.different}). That doesn't guarantee the aged wall will look identical.",
                        )
                    ),
                ),
            ),
            _paint_cases,
        ),
        Task(
            "different_records",
            (
                (
                    MATCH,
                    WALL,
                    CAN,
                    COMPARE,
                    SUGGEST,
                    Assistant(
                        (
                            "The records differ in {match.different}. {result.suggestion}",
                        )
                    ),
                ),
            ),
            _different_cases,
        ),
        Task(
            "visual_only",
            (
                (
                    User(
                        (
                            "How can I compare my {sample} to the {surface} wall without putting paint on it?",
                            "No label lookup: suggest a non-destructive way to check the {sample} against {surface}.",
                            "I have a {sample} for {surface}. How can I assess it without altering the wall?",
                        )
                    ),
                    SUGGEST,
                    Assistant(("{result.suggestion}",)),
                ),
            ),
            _paint_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "wall": (direct_case, _read_wall),
    "can": (direct_case, _read_can),
    "finish": (direct_case, _compare_finish),
    "compare": (direct_case, _compare_records),
    "suggest": (direct_case, _suggest_comparison),
}
