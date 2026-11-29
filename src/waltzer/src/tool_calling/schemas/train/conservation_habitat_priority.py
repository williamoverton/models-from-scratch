from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        habitats = rng.sample(("H101", "H102", "H103", "H104", "H105"), 3)
        scores = rng.sample(range(1, 100), 3)
        rows = list(zip(habitats, scores))
        yield {
            "rows": rows,
            "habitats": "; ".join(f"{name}: {score}" for name, score in rows),
        }


def prepare(*, task_id, case):
    habitat = max(case["rows"], key=lambda row: row[1])[0]
    return Decision(fields=case, arguments={"habitat": habitat})


def resolve(habitat):
    return f"Selected habitat: {habitat}"


def prepare_priority_average(*, task_id, case):
    scores = ", ".join(str(score) for _, score in case["rows"])
    return Decision(fields=case, arguments={"scores": scores})


def resolve_priority_average(scores):
    from fractions import Fraction

    values = [int(score) for score in scores.split(",")]
    return str(Fraction(sum(values), len(values)))


PROTECTION_CLASSES = {
    "H101": "core protection",
    "H102": "buffer",
    "H103": "general management",
    "H104": "core protection",
    "H105": "buffer",
}


def protection_class_cases(rng, count):
    for _ in range(count):
        yield {"habitat_id": rng.choice(tuple(PROTECTION_CLASSES))}


def prepare_habitat_lookup(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve_protection_class(habitat_id):
    return PROTECTION_CLASSES[habitat_id]


RESTORATION_PER_HECTARE = {
    "native meadow seeding": 860,
    "hedgerow renewal": 1480,
    "pond-margin planting": 2175,
}


def restoration_cost_cases(rng, count):
    for _ in range(count):
        yield {
            "area_hectares": str(rng.randint(1, 48)),
            "treatment": rng.choice(tuple(RESTORATION_PER_HECTARE)),
        }


def resolve_restoration_cost(area_hectares, treatment):
    return str(int(area_hectares) * RESTORATION_PER_HECTARE[treatment])


MONITORING_SCHEDULE = {
    ("H101", "spring"): "fortnightly water-level checks",
    ("H101", "autumn"): "one late-season vegetation transect",
    ("H102", "spring"): "monthly seedling counts",
    ("H103", "summer"): "weekly temperature logger downloads",
    ("H104", "summer"): "two canopy surveys, one in June and one in August",
    ("H105", "autumn"): "monthly soil moisture readings",
}


def monitoring_schedule_cases(rng, count):
    for _ in range(count):
        habitat_id, season = rng.choice(tuple(MONITORING_SCHEDULE))
        yield {"habitat_id": habitat_id, "season": season}


def resolve_monitoring_schedule(habitat_id, season):
    return MONITORING_SCHEDULE[habitat_id, season]


SCHEMA = Schema(
    id="conservation_habitat_priority",
    tools=(
        Tool(
            id="conservation_habitat_priority",
            names=(
                "select_priority_habitat",
                "record_habitat_priority",
                "record_selected_habitat",
                "mark_habitat_for_priority",
                "submit_priority_habitat",
                "register_habitat_selection",
                "select_habitat_by_id",
                "save_priority_habitat",
                "mark_selected_habitat",
                "record_priority_action_habitat",
            ),
            descriptions=(
                "Record the selected habitat ID.",
                "Select a habitat for priority action.",
                "Record the supplied habitat identifier as selected.",
                "Mark the identified habitat for priority action.",
                "Submit one selected habitat ID for priority action.",
                "Return confirmation of the selected habitat identifier.",
                "Register the specified habitat as the priority selection.",
                "Record a priority habitat using its supplied ID.",
                "Identify the selected habitat in the priority workflow.",
                "Select the provided habitat ID for priority action.",
            ),
            parameters=(Parameter(names=("habitat", "habitat_id")),),
        ),
        Tool(
            id="summarize_habitat_priority_scores",
            names=("summarize_habitat_priority_scores",),
            descriptions=("Return the average of the submitted habitat scores.",),
            parameters=(Parameter(("scores",)),),
        ),
        Tool(
            id="lookup_habitat_protection_class",
            names=("lookup_habitat_protection_class",),
            descriptions=("Return the protection class of a known habitat.",),
            parameters=(Parameter(("habitat_id",)),),
        ),
        Tool(
            id="estimate_habitat_restoration_cost",
            names=("estimate_habitat_restoration_cost",),
            descriptions=(
                "Estimate restoration costs from acreage and treatment type.",
            ),
            parameters=(
                Parameter(("area_hectares",)),
                Parameter(("treatment",)),
            ),
        ),
        Tool(
            id="preview_habitat_monitoring_plan",
            names=("preview_habitat_monitoring_plan",),
            descriptions=(
                "Show the monitoring schedule for a habitat without selecting it for action.",
            ),
            parameters=(
                Parameter(("habitat_id",)),
                Parameter(("season",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="priority",
            traces=(
                (
                    User(
                        (
                            "Select the habitat with the highest priority score: {habitats}.",
                            "Choose the highest-scoring habitat for priority action: {habitats}.",
                            "From the scores {habitats}, select the highest-scoring habitat for priority action.",
                            "Priority action should go to the habitat with the maximum score. Select it from {habitats}.",
                            "Given habitat scores {habitats}, mark the habitat with the greatest score for priority action.",
                            "Which habitat in {habitats} has the top priority score? Select it for priority action.",
                            "Review {habitats} and record the highest-scoring habitat as the selection for priority action.",
                            "For priority action, choose the habitat whose score is largest among these entries: {habitats}.",
                            "The score list is {habitats}. Select the habitat at the maximum score for priority action.",
                            "Compare the habitat priority scores in {habitats}, then select the leader for priority action.",
                            "Assign priority action to the habitat with the highest score from {habitats}; record that selection.",
                            "Using {habitats}, select for priority action the habitat that outranks all others by score.",
                        )
                    ),
                    Call("conservation_habitat_priority"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="priority_average",
            traces=(
                (
                    User(
                        (
                            "The sample habitat scores are {habitats}. What is their mean priority score? Give an exact fraction if needed, and do not select a habitat.",
                            "Find the arithmetic average of the priority scores in {habitats}. Do not record a priority action.",
                        )
                    ),
                    Call("summarize_habitat_priority_scores"),
                    Assistant(("The mean priority score is {result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="protection_class",
            traces=(
                (
                    User(
                        (
                            "What protection class is recorded for habitat {habitat_id} in the fictional conservation register?",
                            "Check whether the sample register classifies {habitat_id} as core protection, buffer, or general management.",
                        )
                    ),
                    Call("lookup_habitat_protection_class"),
                    Assistant(("Recorded protection class: {result}.",)),
                ),
            ),
            cases=protection_class_cases,
        ),
        Task(
            id="restoration_cost",
            traces=(
                (
                    User(
                        (
                            "I need a rough budget to apply {treatment} to {area_hectares} hectares. What is the total using the fictional program’s per-hectare rate?",
                            "Estimate the cost of treating {area_hectares} ha with {treatment} under the sample restoration tariff.",
                        )
                    ),
                    Call("estimate_habitat_restoration_cost"),
                    Assistant(("The estimated restoration cost is ${result}.",)),
                ),
            ),
            cases=restoration_cost_cases,
        ),
        Task(
            id="monitoring_schedule",
            traces=(
                (
                    User(
                        (
                            "Preview the monitoring schedule for {habitat_id} in {season}; do not select the site for priority action.",
                            "For sample habitat {habitat_id}, when are monitoring checks planned in {season}? I just want the schedule.",
                        )
                    ),
                    Call("preview_habitat_monitoring_plan"),
                    Assistant(("Scheduled monitoring: {result}.",)),
                ),
            ),
            cases=monitoring_schedule_cases,
        ),
    ),
)


SIMULATIONS = {
    "conservation_habitat_priority": (prepare, resolve),
    "summarize_habitat_priority_scores": (
        prepare_priority_average,
        resolve_priority_average,
    ),
    "lookup_habitat_protection_class": (
        prepare_habitat_lookup,
        resolve_protection_class,
    ),
    "estimate_habitat_restoration_cost": (
        prepare_habitat_lookup,
        resolve_restoration_cost,
    ),
    "preview_habitat_monitoring_plan": (
        prepare_habitat_lookup,
        resolve_monitoring_schedule,
    ),
}
