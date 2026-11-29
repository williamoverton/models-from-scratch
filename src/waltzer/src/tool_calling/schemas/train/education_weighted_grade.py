from decimal import Decimal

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
            "homework": str(rng.randint(40, 100)),
            "exam": str(rng.randint(40, 100)),
            "homework_weight": str(rng.choice((20, 30, 40, 50, 60))),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(homework, exam, homework_weight):
    weight = Decimal(homework_weight)
    grade = (Decimal(homework) * weight + Decimal(exam) * (100 - weight)) / 100
    return f"{grade:.2f}"


def gap_cases(rng, count):
    for case in cases(rng, count):
        yield {"homework": case["homework"], "exam": case["exam"]}


def exam_weight_cases(rng, count):
    for case in cases(rng, count):
        yield {"homework_weight": case["homework_weight"]}


def homework_points_cases(rng, count):
    for case in cases(rng, count):
        yield {"homework": case["homework"], "homework_weight": case["homework_weight"]}


def grade_band_cases(rng, count):
    for case in cases(rng, count):
        yield {"exam": case["exam"]}


def resolve_measure_exam_homework_gap(homework, exam):
    return str(abs(Decimal(homework) - Decimal(exam)))


def resolve_calculate_exam_weight(homework_weight):
    return str(100 - int(homework_weight))


def resolve_count_homework_grade_points(homework, homework_weight):
    return f"{Decimal(homework) * Decimal(homework_weight) / 100:.2f}"


def resolve_get_exam_grade_band(exam):
    score = int(exam)
    return next(
        (
            band
            for threshold, band in ((90, "A"), (80, "B"), (70, "C"), (60, "D"))
            if score >= threshold
        ),
        "F",
    )


SCHEMA = Schema(
    id="education_weighted_grade",
    tools=(
        Tool(
            id="education_weighted_grade",
            names=(
                "calculate_weighted_grade",
                "compute_course_grade",
                "compute_weighted_grade",
                "calculate_course_grade",
                "weighted_homework_exam_grade",
                "compute_grade_from_weights",
                "calculate_final_weighted_grade",
                "derive_course_grade",
                "calculate_homework_exam_grade",
                "get_weighted_course_grade",
            ),
            descriptions=(
                "Calculate the weighted grade from homework, exam, and homework weight percentages.",
                "Compute a weighted course grade using the exam for the remaining weight.",
                "Compute the weighted grade with the exam taking the remaining weight.",
                "Calculate the course grade from homework, exam, and homework weight percentages.",
                "Weight homework by its percentage and the exam by the remaining percentage.",
                "Compute the weighted grade from homework, exam, and homework weight.",
                "Calculate the grade using the exam for the weight not assigned to homework.",
                "Derive a weighted course grade from both scores and homework percentage.",
                "Calculate a homework and exam grade with the exam receiving the remaining weight.",
                "Get the weighted grade using homework weight and its complement for the exam.",
            ),
            parameters=(
                Parameter(names=("homework", "homework_score")),
                Parameter(names=("exam", "exam_score")),
                Parameter(names=("homework_weight", "homework_percent")),
            ),
        ),
        Tool(
            id="measure_exam_homework_gap",
            names=("measure_exam_homework_gap",),
            descriptions=("Find the percentage-point gap between scores.",),
            parameters=(
                Parameter(("homework",)),
                Parameter(("exam",)),
            ),
        ),
        Tool(
            id="calculate_exam_weight",
            names=("calculate_exam_weight",),
            descriptions=("Return the percentage of the grade reserved for the exam.",),
            parameters=(Parameter(("homework_weight",)),),
        ),
        Tool(
            id="count_homework_grade_points",
            names=("count_homework_grade_points",),
            descriptions=("Calculate the homework portion of the grade only.",),
            parameters=(
                Parameter(("homework",)),
                Parameter(("homework_weight",)),
            ),
        ),
        Tool(
            id="get_exam_grade_band",
            names=("get_exam_grade_band",),
            descriptions=("Map the unweighted exam score to a grade band.",),
            parameters=(Parameter(("exam",)),),
        ),
    ),
    tasks=(
        Task(
            id="grade",
            traces=(
                (
                    User(
                        (
                            "Homework is {homework}% and exam is {exam}%. Homework counts {homework_weight}% and the exam counts the rest. Calculate the weighted grade to two decimals.",
                            "With homework at {homework}% and the exam at {exam}%, weight homework {homework_weight}% and the exam the remainder. Give the grade to two decimals.",
                            "Find the two-decimal course grade for homework {homework}% and exam {exam}% when homework is worth {homework_weight}% and the exam is worth the rest.",
                            "The homework score is {homework}%, the exam score is {exam}%, and homework's weight is {homework_weight}%. The exam gets the remaining weight. Calculate the grade to two decimals.",
                            "Calculate the weighted percentage, rounded to two decimals: homework {homework}% at {homework_weight}%, exam {exam}% at the remaining weight.",
                            "A student earned {homework}% on homework and {exam}% on the exam. Homework is {homework_weight}% of the grade and the exam is the rest. What is the grade to two decimals?",
                            "Use {homework_weight}% for homework scored {homework}% and the balance for an exam scored {exam}%. Report the weighted grade to two decimal places.",
                            "What is the final weighted grade to two decimals if homework is {homework}%, the exam is {exam}%, homework counts {homework_weight}%, and the exam counts the rest?",
                            "Combine a {homework}% homework score with a {exam}% exam score using a {homework_weight}% homework weight and the remaining exam weight. Give two decimals.",
                            "Homework: {homework}%; exam: {exam}%; homework weight: {homework_weight}%. The exam has the remaining weight. Calculate the grade to two decimals.",
                            "Determine the weighted grade to two decimal places from {homework}% homework, {exam}% exam, and {homework_weight}% homework weight; assign the rest to the exam.",
                        )
                    ),
                    Call("education_weighted_grade"),
                    Assistant(("The weighted grade is {result}%.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="score_gap",
            traces=(
                (
                    User(
                        (
                            "Homework was {homework}% and the exam was {exam}%. What is the absolute gap in percentage points?",
                            "How many percentage points separate the raw homework mark of {homework}% from the raw exam mark of {exam}%?",
                        )
                    ),
                    Call("measure_exam_homework_gap"),
                    Assistant(("The scores are {result} percentage points apart.",)),
                ),
            ),
            cases=gap_cases,
        ),
        Task(
            id="exam_weight",
            traces=(
                (
                    User(
                        (
                            "Homework counts for {homework_weight}% of the final mark and the exam makes up the rest. What is the exam weight?",
                            "There are only two grade components. If homework is worth {homework_weight}%, what percentage goes to the exam?",
                        )
                    ),
                    Call("calculate_exam_weight"),
                    Assistant(("The exam is worth {result}% of the grade.",)),
                ),
            ),
            cases=exam_weight_cases,
        ),
        Task(
            id="homework_points",
            traces=(
                (
                    User(
                        (
                            "I earned {homework}% on homework, which weighs {homework_weight}% of my course grade. How many points out of 100 does homework alone contribute?",
                            "Apply the {homework_weight}% weight to my {homework}% homework score and report just its contribution to the final grade.",
                        )
                    ),
                    Call("count_homework_grade_points"),
                    Assistant(("Homework contributes {result} points out of 100.",)),
                ),
            ),
            cases=homework_points_cases,
        ),
        Task(
            id="exam_band",
            traces=(
                (
                    User(
                        (
                            "My raw exam score was {exam}%. What is the letter grade on this scale: A from 90, B from 80, C from 70, D from 60, F below 60?",
                            "Assign a letter to an unweighted exam mark of {exam}% using the cutoffs A≥90, B≥80, C≥70, D≥60, and F otherwise.",
                        )
                    ),
                    Call("get_exam_grade_band"),
                    Assistant(("The exam grade is {result}.",)),
                ),
            ),
            cases=grade_band_cases,
        ),
    ),
)


SIMULATIONS = {
    "education_weighted_grade": (prepare, resolve),
    "measure_exam_homework_gap": (direct_case, resolve_measure_exam_homework_gap),
    "calculate_exam_weight": (direct_case, resolve_calculate_exam_weight),
    "count_homework_grade_points": (direct_case, resolve_count_homework_grade_points),
    "get_exam_grade_band": (direct_case, resolve_get_exam_grade_band),
}
