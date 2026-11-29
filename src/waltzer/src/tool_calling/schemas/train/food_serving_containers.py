from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        yield {
            "servings": str(rng.randint(1, 100)),
            "capacity": str(rng.randint(1, 12)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(servings, capacity):
    servings, capacity = int(servings), int(capacity)
    return str((servings + capacity - 1) // capacity)


LID_COUNTS = {"BX-04": 24, "BX-08": 7, "BX-12": 0, "BX-16": 36}


def cases_count_spare_serving_slots(rng, count):
    for _ in range(count):
        containers, capacity = rng.randint(1, 16), rng.randint(2, 12)
        yield {
            "servings": str(rng.randint(1, containers * capacity)),
            "capacity": str(capacity),
            "containers_on_hand": str(containers),
        }


def resolve_count_spare_serving_slots(servings, capacity, containers_on_hand):
    return str(int(containers_on_hand) * int(capacity) - int(servings))


def resolve_find_final_container_fill(servings, capacity):
    return str(int(servings) % int(capacity))


def cases_estimate_container_lid_stock(rng, count):
    for _ in range(count):
        yield {"container_model": rng.choice(tuple(LID_COUNTS))}


def resolve_estimate_container_lid_stock(container_model):
    return str(LID_COUNTS[container_model])


def cases_calculate_portion_scale_weight(rng, count):
    for case in cases(rng, count):
        yield {
            "servings": case["servings"],
            "grams_per_serving": str(rng.randint(20, 350)),
        }


def resolve_calculate_portion_scale_weight(servings, grams_per_serving):
    return f"{int(servings) * int(grams_per_serving)} g"


SCHEMA = Schema(
    id="food_required_containers",
    tools=(
        Tool(
            id="food_required_containers",
            names=(
                "calculate_container_count",
                "count_serving_containers",
                "compute_required_containers",
                "calculate_serving_container_count",
                "determine_whole_containers",
                "find_required_serving_containers",
                "compute_packing_container_count",
                "calculate_minimum_containers",
                "count_containers_for_servings",
                "get_serving_container_requirement",
            ),
            descriptions=(
                "Calculate the minimum whole containers needed for servings at a fixed capacity.",
                "Divide servings by container capacity and round up.",
                "Compute the whole container count needed to hold the specified servings.",
                "Find the minimum number of containers for a serving count and per-container capacity.",
                "Return the ceiling of servings divided by servings per container.",
                "Determine how many whole containers are required at the given capacity.",
                "Calculate the number of containers for the servings, rounding up.",
                "Compute the smallest whole container count that accommodates all servings.",
                "Find the container requirement from servings and capacity, rounded up.",
                "Divide the serving count by container capacity and round up to a whole container.",
            ),
            parameters=(
                Parameter(names=("servings", "serving_count")),
                Parameter(names=("capacity", "servings_per_container")),
            ),
        ),
        Tool(
            id="count_spare_serving_slots",
            names=("count_spare_serving_slots",),
            descriptions=(
                "Count unused serving slots in a fixed supply of containers.",
            ),
            parameters=(
                Parameter(("servings",)),
                Parameter(("capacity",)),
                Parameter(("containers_on_hand",)),
            ),
        ),
        Tool(
            id="find_final_container_fill",
            names=("find_final_container_fill",),
            descriptions=(
                "Find the number of leftover servings after filling whole containers.",
            ),
            parameters=(
                Parameter(("servings",)),
                Parameter(("capacity",)),
            ),
        ),
        Tool(
            id="estimate_container_lid_stock",
            names=("estimate_container_lid_stock",),
            descriptions=("Report the current stock of lids for a container model.",),
            parameters=(Parameter(("container_model",)),),
        ),
        Tool(
            id="calculate_portion_scale_weight",
            names=("calculate_portion_scale_weight",),
            descriptions=("Convert a portion count to total packing weight.",),
            parameters=(
                Parameter(("servings",)),
                Parameter(("grams_per_serving",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="containers",
            traces=(
                (
                    User(
                        (
                            "How many whole containers are needed for {servings} servings if each holds {capacity} servings? Round up.",
                            "Pack {servings} servings into containers holding {capacity} servings each. Give the minimum number of whole containers.",
                            "What is the minimum whole container count for {servings} servings at {capacity} servings per container?",
                            "Allowing {capacity} servings per container, how many whole containers hold all {servings} servings? Round up.",
                            "Calculate containers for {servings} servings, each holding {capacity}; round up to a whole container.",
                            "We have {servings} servings and containers with capacity {capacity}. How many whole containers are needed?",
                            "Divide {servings} servings into containers of {capacity}, rounding up. How many containers?",
                            "Find the smallest number of whole containers that can hold {servings} servings at {capacity} per container.",
                            "If each container holds {capacity} servings, how many whole containers must I use for {servings} servings?",
                            "Determine the whole-container requirement for {servings} servings with {capacity} servings of capacity each; round up.",
                            "For {servings} servings, how many containers of {capacity} servings are required, including a partially filled one?",
                            "Pack all {servings} servings at {capacity} per container and report the minimum whole containers.",
                        )
                    ),
                    Call("food_required_containers"),
                    Assistant(
                        ("{result} containers.", "Required containers: {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count_spare_serving_slots",
            traces=(
                (
                    User(
                        (
                            "I have {containers_on_hand} containers holding {capacity} servings each. After packing {servings} servings, how many slots remain unused?",
                            "How many more servings could fit after putting {servings} servings into {containers_on_hand} containers with {capacity} slots apiece?",
                        )
                    ),
                    Call("count_spare_serving_slots"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_count_spare_serving_slots,
        ),
        Task(
            id="find_final_container_fill",
            traces=(
                (
                    User(
                        (
                            "If each container holds {capacity} servings, how many of {servings} servings are left after filling all possible whole containers?",
                            "Pack {servings} servings into {capacity}-serving containers. How many go in the partial container? Give zero if all containers are full.",
                        )
                    ),
                    Call("find_final_container_fill"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="estimate_container_lid_stock",
            traces=(
                (
                    User(
                        (
                            "How many compatible lids are in sample stock for container model {container_model}?",
                            "Look up the current demo stock count of lids for box model {container_model}, not the count of boxes.",
                        )
                    ),
                    Call("estimate_container_lid_stock"),
                    Assistant(("{result} lids",)),
                ),
            ),
            cases=cases_estimate_container_lid_stock,
        ),
        Task(
            id="calculate_portion_scale_weight",
            traces=(
                (
                    User(
                        (
                            "What total weight should the scale show for {servings} portions at {grams_per_serving} g apiece? Ignore container weight.",
                            "Give the net packing weight for {servings} servings of {grams_per_serving} grams each.",
                        )
                    ),
                    Call("calculate_portion_scale_weight"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_calculate_portion_scale_weight,
        ),
    ),
)


SIMULATIONS = {
    "food_required_containers": (prepare, resolve),
    "count_spare_serving_slots": (direct_case, resolve_count_spare_serving_slots),
    "find_final_container_fill": (direct_case, resolve_find_final_container_fill),
    "estimate_container_lid_stock": (direct_case, resolve_estimate_container_lid_stock),
    "calculate_portion_scale_weight": (
        direct_case,
        resolve_calculate_portion_scale_weight,
    ),
}
