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
        threshold = rng.randint(50, 100)
        yield {
            "measurement": str(threshold + rng.randint(-10, 10)),
            "threshold": str(threshold),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(measurement, threshold):
    return "ready" if int(measurement) >= int(threshold) else "not ready"


def sample_average_cases(rng, count):
    for _ in range(count):
        scores = rng.choices(range(40, 101), k=rng.randint(3, 6))
        yield {"sample_scores": ", ".join(map(str, scores))}


def resolve_sample_average(sample_scores):
    from fractions import Fraction

    scores = [int(score) for score in sample_scores.split(",")]
    return str(Fraction(sum(scores), len(scores)))


MATURITY_RUBRICS = {
    ("carrots", "visual"): "shoulder diameter and color",
    ("carrots", "sample cut"): "core color and texture",
    ("tomatoes", "visual"): "skin color and color evenness",
    ("tomatoes", "sample cut"): "seed gel and flesh firmness",
    ("peas", "visual"): "pod fill and pod color",
    ("peas", "sample cut"): "seed size and tenderness",
}


def maturity_scale_cases(rng, count):
    for _ in range(count):
        crop, scale_name = rng.choice(tuple(MATURITY_RUBRICS))
        yield {"crop": crop, "scale_name": scale_name}


def resolve_maturity_scale(crop, scale_name):
    return MATURITY_RUBRICS[crop, scale_name]


STORAGE_GRADES = {
    ("small", "no"): "B",
    ("small", "minor"): "C",
    ("small", "major"): "not for storage",
    ("medium", "no"): "A",
    ("medium", "minor"): "B",
    ("medium", "major"): "not for storage",
    ("large", "no"): "A",
    ("large", "minor"): "C",
    ("large", "major"): "not for storage",
}


def storage_grade_cases(rng, count):
    for _ in range(count):
        size_grade, surface_defects = rng.choice(tuple(STORAGE_GRADES))
        yield {"size_grade": size_grade, "surface_defects": surface_defects}


def resolve_storage_grade(size_grade, surface_defects):
    return STORAGE_GRADES[size_grade, surface_defects]


TYPICAL_GROWING_DAYS = {"carrots": 72, "tomatoes": 85, "peas": 60, "lettuce": 45}


def days_to_maturity_cases(rng, count):
    from datetime import date, timedelta

    start = date(2026, 3, 1)
    for _ in range(count):
        planted = start + timedelta(days=rng.randrange(91))
        yield {
            "crop": rng.choice(tuple(TYPICAL_GROWING_DAYS)),
            "planting_date": planted.isoformat(),
        }


def resolve_days_to_maturity(crop, planting_date):
    from datetime import date

    days_elapsed = (date(2026, 6, 1) - date.fromisoformat(planting_date)).days
    return str(max(0, TYPICAL_GROWING_DAYS[crop] - days_elapsed))


SCHEMA = Schema(
    id="agriculture_harvest_readiness",
    tools=(
        Tool(
            id="agriculture_harvest_readiness",
            names=(
                "check_harvest_readiness",
                "assess_crop_readiness",
                "classify_harvest_status",
                "compare_maturity_threshold",
                "evaluate_crop_maturity",
                "determine_harvest_readiness",
                "check_crop_maturity_score",
                "evaluate_harvest_threshold",
                "classify_crop_as_ready",
                "assess_maturity_for_harvest",
            ),
            descriptions=(
                "Classify a crop as ready when its measured maturity score meets or exceeds the threshold.",
                "Compare a maturity score with the inclusive harvest threshold.",
                "Return ready if the measurement is at least the threshold, otherwise not ready.",
                "Evaluate whether a maturity score reaches the minimum harvest score.",
                "Determine harvest readiness using an inclusive score cutoff.",
                "Classify the crop by comparing its measurement to the threshold.",
                "Check whether measured maturity meets the required score.",
                "Report ready or not ready from the score and inclusive threshold.",
                "Assess maturity against the minimum score for harvest.",
                "Treat equality with the threshold as harvest ready.",
            ),
            parameters=(
                Parameter(names=("measurement", "maturity_score")),
                Parameter(names=("threshold", "minimum_score")),
            ),
        ),
        Tool(
            id="estimate_crop_days_to_maturity",
            names=("estimate_crop_days_to_maturity",),
            descriptions=(
                "Estimate days left using planting date and typical crop duration.",
            ),
            parameters=(
                Parameter(("crop",)),
                Parameter(("planting_date",)),
            ),
        ),
        Tool(
            id="lookup_crop_maturity_scale",
            names=("lookup_crop_maturity_scale",),
            descriptions=("Describe the scoring rubric for a particular crop.",),
            parameters=(
                Parameter(("crop",)),
                Parameter(("scale_name",)),
            ),
        ),
        Tool(
            id="grade_harvested_produce",
            names=("grade_harvested_produce",),
            descriptions=("Assign a storage grade to produce already picked.",),
            parameters=(
                Parameter(("size_grade",)),
                Parameter(("surface_defects",)),
            ),
        ),
        Tool(
            id="calculate_crop_sample_average",
            names=("calculate_crop_sample_average",),
            descriptions=("Average the maturity scores from several sampled plants.",),
            parameters=(Parameter(("sample_scores",)),),
        ),
    ),
    tasks=(
        Task(
            id="readiness",
            traces=(
                (
                    User(
                        (
                            "A crop's maturity score is {measurement}; harvest is ready at a score of at least {threshold}. Is it ready?",
                            "The harvest threshold is {threshold} inclusive and the crop scored {measurement}. Report ready or not ready.",
                            "A maturity reading of {measurement} must reach {threshold} to qualify for harvest. Equality qualifies; classify the crop as ready or not ready.",
                            "Is a crop with score {measurement} ready to harvest? The minimum is {threshold}, and meeting that number exactly is sufficient.",
                            "Compare {measurement} with the inclusive maturity cutoff {threshold}; return ready if the crop meets or exceeds it, otherwise not ready.",
                            "Harvest readiness requires at least {threshold} points. This crop measured {measurement}; give its status as ready or not ready.",
                            "Using {threshold} as the minimum harvest score, assess the {measurement} maturity measurement. A score equal to the minimum is ready.",
                            "The maturity test returned {measurement}. Classify harvest readiness against {threshold}: scores at or above the threshold are ready, lower scores are not ready.",
                            "For a crop to be ready, its maturity score must be no less than {threshold}. The observed score is {measurement}; what is its readiness status?",
                            "Report ready or not ready for the crop scored {measurement}, allowing harvest when the score equals or exceeds {threshold}.",
                            "A harvest cutoff of {threshold} includes the boundary itself. Given a measured maturity of {measurement}, determine whether the crop is ready.",
                            "Does {measurement} meet the required maturity score of {threshold}? Treat equality as ready and lower scores as not ready.",
                        )
                    ),
                    Call("agriculture_harvest_readiness"),
                    Assistant(("The crop is {result}.", "Harvest status: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="sample_average",
            traces=(
                (
                    User(
                        (
                            "Maturity scores for plants in one plot were {sample_scores}. What is their mean? Use an exact fraction if needed.",
                            "Combine these sample readings by taking their arithmetic mean: {sample_scores}. Give an exact value, without classifying readiness.",
                        )
                    ),
                    Call("calculate_crop_sample_average"),
                    Assistant(("The average maturity score is {result}.",)),
                ),
            ),
            cases=sample_average_cases,
        ),
        Task(
            id="maturity_scale",
            traces=(
                (
                    User(
                        (
                            "What observations count in the sample {scale_name} maturity rubric for {crop}?",
                            "In the fictional grower guide, which signs of maturity does the {scale_name} assessment for {crop} score?",
                        )
                    ),
                    Call("lookup_crop_maturity_scale"),
                    Assistant(("The rubric scores {result}.",)),
                ),
            ),
            cases=maturity_scale_cases,
        ),
        Task(
            id="storage_grade",
            traces=(
                (
                    User(
                        (
                            "In the sample packhouse, what storage grade goes to already-picked produce with size grade {size_grade} and {surface_defects} surface defects?",
                            "Put a harvested lot in its fictional storage grade. The size grade is {size_grade}; inspectors noted {surface_defects} surface defects.",
                        )
                    ),
                    Call("grade_harvested_produce"),
                    Assistant(("Assigned storage grade: {result}.",)),
                ),
            ),
            cases=storage_grade_cases,
        ),
        Task(
            id="days_to_maturity",
            traces=(
                (
                    User(
                        (
                            "The sample planning calendar is as of 2026-06-01. I planted {crop} on {planting_date}; using its typical growing duration, estimate days still to go. Give zero if it should already be mature.",
                            "How many days remain to typical maturity for {crop} planted on {planting_date}, using the fictional grower schedule as of June 1, 2026?",
                        )
                    ),
                    Call("estimate_crop_days_to_maturity"),
                    Assistant(("Estimated time remaining: {result} days.",)),
                ),
            ),
            cases=days_to_maturity_cases,
        ),
    ),
)


SIMULATIONS = {
    "agriculture_harvest_readiness": (prepare, resolve),
    "calculate_crop_sample_average": (prepare, resolve_sample_average),
    "lookup_crop_maturity_scale": (prepare, resolve_maturity_scale),
    "grade_harvested_produce": (prepare, resolve_storage_grade),
    "estimate_crop_days_to_maturity": (prepare, resolve_days_to_maturity),
}
