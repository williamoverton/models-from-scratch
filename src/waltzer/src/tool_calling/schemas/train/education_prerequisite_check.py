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
    courses = ("Algebra", "Biology", "Chemistry", "History", "Physics", "Statistics")
    for _ in range(count):
        required = rng.sample(courses, 2)
        completed = rng.sample(courses, rng.randint(1, 5))
        yield {"required": ", ".join(required), "completed": ", ".join(completed)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(required, completed):
    missing = set(required.split(", ")) - set(completed.split(", "))
    return "eligible" if not missing else "not eligible"


COREQUISITES = {
    "Applied Physics": ("Physics Lab",),
    "Data Methods": ("Statistics Workshop", "Computing Studio"),
    "World History": (),
    "Field Ecology": ("Ecology Lab", "Field Safety"),
}

COURSE_TOPICS = {
    "Algebra": "mathematics",
    "Biology": "life science",
    "Chemistry": "physical science",
    "History": "humanities",
    "Physics": "physical science",
    "Statistics": "mathematics",
}


def completed_sort_cases(rng, count):
    for case in cases(rng, count):
        yield {"completed_courses": case["completed"]}


def prerequisite_list_cases(rng, count):
    for _ in range(count):
        courses = rng.sample(tuple(COURSE_TOPICS), rng.randint(1, 5))
        yield {"required_courses": ", ".join(courses)}


def corequisite_cases(rng, count):
    for _ in range(count):
        yield {"course": rng.choice(tuple(COREQUISITES))}


def resolve_sort_completed_courses(completed_courses):
    return ", ".join(sorted(completed_courses.split(", "), key=str.casefold))


def resolve_count_required_courses(required_courses):
    return str(len(required_courses.split(", ")))


def resolve_read_course_corequisites(course):
    return ", ".join(COREQUISITES[course]) or "none"


def resolve_list_prerequisite_topics(required_courses):
    return ", ".join(
        sorted({COURSE_TOPICS[course] for course in required_courses.split(", ")})
    )


SCHEMA = Schema(
    id="education_prerequisite_check",
    tools=(
        Tool(
            id="education_prerequisite_check",
            names=(
                "check_prerequisites",
                "check_course_eligibility",
                "verify_prerequisites",
                "determine_course_eligibility",
                "assess_prerequisite_completion",
                "evaluate_course_eligibility",
                "compare_required_courses",
                "check_required_courses",
                "verify_course_requirements",
                "assess_course_prerequisites",
            ),
            descriptions=(
                "Check whether every required course is among the completed courses.",
                "Determine eligibility from required and completed course lists.",
                "Check that all required courses are completed.",
                "Determine eligibility by whether every required course is completed.",
                "Assess whether completed courses include every required course.",
                "Evaluate eligibility from the required and completed course lists.",
                "Compare required courses with completed courses for eligibility.",
                "Check whether each required course appears in the completed list.",
                "Verify that all course requirements are in the completed list.",
                "Assess prerequisite eligibility using required and completed courses.",
            ),
            parameters=(
                Parameter(names=("required", "required_courses")),
                Parameter(names=("completed", "completed_courses")),
            ),
        ),
        Tool(
            id="count_required_courses",
            names=("count_required_courses",),
            descriptions=("Count the courses listed as prerequisites.",),
            parameters=(Parameter(("required_courses",)),),
        ),
        Tool(
            id="sort_completed_courses",
            names=("sort_completed_courses",),
            descriptions=("Alphabetize the completed course names.",),
            parameters=(Parameter(("completed_courses",)),),
        ),
        Tool(
            id="read_course_corequisites",
            names=("read_course_corequisites",),
            descriptions=("List courses taken concurrently with this course.",),
            parameters=(Parameter(("course",)),),
        ),
        Tool(
            id="list_prerequisite_topics",
            names=("list_prerequisite_topics",),
            descriptions=("Summarize the subject areas covered by prerequisites.",),
            parameters=(Parameter(("required_courses",)),),
        ),
    ),
    tasks=(
        Task(
            id="check",
            traces=(
                (
                    User(
                        (
                            "Required courses: {required}. Completed courses: {completed}. Is the student eligible? Eligibility requires completing every required course.",
                            "A student completed {completed}; the requirements are {required}. Is the student eligible if every required course must be completed?",
                            "Check eligibility: prerequisites are {required}, and completed courses are {completed}. All required courses must be complete.",
                            "Does {completed} satisfy all required courses {required}? A student is eligible only after completing every requirement.",
                            "Determine whether the student is eligible. They completed {completed} and must have completed every course in {required}.",
                            "The course requires {required}; the student has taken {completed}. Eligibility means all required courses are completed. Are they eligible?",
                            "Compare required courses {required} against completed courses {completed}. Is every requirement met for eligibility?",
                            "For eligibility, all prerequisites must be completed. Required: {required}. Completed: {completed}. Is the student eligible?",
                            "Has the student completed every required course in {required}, given the completed list {completed}? Report eligibility.",
                            "A student needs all of {required} and has completed {completed}. Determine whether they are eligible.",
                            "Evaluate course eligibility for completed courses {completed} and required courses {required}, requiring every listed prerequisite.",
                        )
                    ),
                    Call("education_prerequisite_check"),
                    Assistant(("The student is {result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="alphabetize",
            traces=(
                (
                    User(
                        (
                            "Alphabetize these completed courses for the transcript: {completed_courses}.",
                            "Put the completed course names {completed_courses} in A–Z order.",
                        )
                    ),
                    Call("sort_completed_courses"),
                    Assistant(("Transcript order: {result}.",)),
                ),
            ),
            cases=completed_sort_cases,
        ),
        Task(
            id="count_required",
            traces=(
                (
                    User(
                        (
                            "How many courses are listed as prerequisites here: {required_courses}?",
                            "Count the entries in this list of required courses: {required_courses}.",
                        )
                    ),
                    Call("count_required_courses"),
                    Assistant(("Prerequisites listed: {result}.",)),
                ),
            ),
            cases=prerequisite_list_cases,
        ),
        Task(
            id="corequisites",
            traces=(
                (
                    User(
                        (
                            "Which courses must be taken at the same time as {course} according to the sample catalog?",
                            "Look up courses to take alongside {course} in the sample catalog; do not list prerequisites.",
                        )
                    ),
                    Call("read_course_corequisites"),
                    Assistant(("Corequisites: {result}.",)),
                ),
            ),
            cases=corequisite_cases,
        ),
        Task(
            id="prerequisite_topics",
            traces=(
                (
                    User(
                        (
                            "What broad subject areas are covered by the prerequisites {required_courses}? List each area once.",
                            "Summarize these prerequisites by subject area, without repeating areas: {required_courses}.",
                        )
                    ),
                    Call("list_prerequisite_topics"),
                    Assistant(("Subject areas: {result}.",)),
                ),
            ),
            cases=prerequisite_list_cases,
        ),
    ),
)


SIMULATIONS = {
    "education_prerequisite_check": (prepare, resolve),
    "sort_completed_courses": (direct_case, resolve_sort_completed_courses),
    "count_required_courses": (direct_case, resolve_count_required_courses),
    "read_course_corequisites": (direct_case, resolve_read_course_corequisites),
    "list_prerequisite_topics": (direct_case, resolve_list_prerequisite_topics),
}
