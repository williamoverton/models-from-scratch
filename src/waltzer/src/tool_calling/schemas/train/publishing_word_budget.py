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
        budget = rng.randint(8, 30) * 100
        used = rng.randint(1, budget // 100) * 100
        yield {"budget": str(budget), "used": str(used)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(budget, used):
    return str(int(budget) - int(used))


def cases_calculate_word_budget_utilization(rng, count):
    for _ in range(count):
        limit = rng.randint(4, 36) * 100
        written = rng.randint(0, limit // 25) * 25
        yield {"word_limit": str(limit), "words_written": str(written)}


def calculate_word_budget_utilization(word_limit, words_written):
    return (
        f"{100 * int(words_written) / int(word_limit):.2f}".rstrip("0").rstrip(".")
        + "%"
    )


def cases_estimate_manuscript_pages(rng, count):
    for _ in range(count):
        yield {
            "word_count": str(rng.randint(320, 9000)),
            "words_per_page": rng.choice(("200", "250", "300", "350")),
        }


def estimate_manuscript_pages(word_count, words_per_page):
    per_page = int(words_per_page)
    return str((int(word_count) + per_page - 1) // per_page)


def cases_estimate_copy_reading_time(rng, count):
    for _ in range(count):
        yield {
            "words_written": str(rng.randint(200, 3000)),
            "words_per_minute": rng.choice(("180", "200", "240", "260")),
        }


def estimate_copy_reading_time(words_written, words_per_minute):
    pace = int(words_per_minute)
    return str((int(words_written) + pace - 1) // pace)


def cases_allocate_section_targets(rng, count):
    for _ in range(count):
        sections = rng.randint(2, 10)
        per_section = rng.randint(8, 40) * 25
        yield {
            "word_limit": str(sections * per_section),
            "section_count": str(sections),
        }


def allocate_section_targets(word_limit, section_count):
    return str(int(word_limit) // int(section_count))


SCHEMA = Schema(
    id="publishing_word_budget",
    tools=(
        Tool(
            id="publishing_word_budget",
            names=(
                "calculate_words_remaining",
                "compute_word_budget",
                "subtract_words_used",
                "find_remaining_words",
                "calculate_word_allowance",
                "determine_words_left",
                "compute_remaining_word_budget",
                "get_words_remaining",
                "work_out_word_balance",
                "subtract_word_usage",
            ),
            descriptions=(
                "Subtract used words from the total word budget.",
                "Calculate the remaining word allowance.",
                "Find words left by subtracting words used from the budget.",
                "Compute the unused portion of an article's word limit.",
                "Determine the remaining words from a budget and current usage.",
                "Subtract the written word count from the word allowance.",
                "Calculate the word budget balance after words already used.",
                "Return the difference between the word limit and words used.",
                "Work out how many words remain under the article budget.",
                "Compute remaining allowance from the total and used word counts.",
            ),
            parameters=(
                Parameter(names=("budget", "word_limit")),
                Parameter(names=("used", "words_used")),
            ),
        ),
        Tool(
            id="estimate_manuscript_pages",
            names=("estimate_manuscript_pages",),
            descriptions=("Estimate the page count from words and page density.",),
            parameters=(Parameter(("word_count",)), Parameter(("words_per_page",))),
        ),
        Tool(
            id="calculate_word_budget_utilization",
            names=("calculate_word_budget_utilization",),
            descriptions=("Return the percentage of the allowance already used.",),
            parameters=(Parameter(("word_limit",)), Parameter(("words_written",))),
        ),
        Tool(
            id="estimate_copy_reading_time",
            names=("estimate_copy_reading_time",),
            descriptions=("Convert the current copy length to whole reading minutes.",),
            parameters=(
                Parameter(("words_written",)),
                Parameter(("words_per_minute",)),
            ),
        ),
        Tool(
            id="allocate_section_targets",
            names=("allocate_section_targets",),
            descriptions=(
                "Divide a total word allowance across a fixed number of sections.",
            ),
            parameters=(Parameter(("word_limit",)), Parameter(("section_count",))),
        ),
    ),
    tasks=(
        Task(
            id="remaining",
            traces=(
                (
                    User(
                        (
                            "The article budget is {budget} words and {used} are already written. How many words remain?",
                            "A {budget}-word limit has {used} words used. Calculate the remaining allowance.",
                            "With {used} words written from a {budget}-word budget, how many are left?",
                            "Subtract {used} used words from the {budget}-word article allowance.",
                            "Find the remaining words: budget {budget}, written {used}.",
                            "An article may use {budget} words and has used {used}. What is its balance?",
                            "How many words remain if {used} of {budget} have been written?",
                            "Calculate the unused portion of a {budget}-word limit after {used} words.",
                            "The word allowance is {budget}; {used} words are complete. Find the remainder.",
                            "Determine the words left in a {budget}-word budget with {used} used.",
                            "For an article capped at {budget} words, subtract the {used} already written.",
                            "What is the remaining word allowance after using {used} out of {budget} words?",
                        )
                    ),
                    Call("publishing_word_budget"),
                    Assistant(("{result} words remain.", "Remaining: {result} words.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_word_budget_utilization",
            traces=(
                (
                    User(
                        (
                            "I have written {words_written} words of a {word_limit}-word allowance. What percent have I used?",
                            "How much of my {word_limit}-word limit is used by a {words_written}-word draft, as a percentage?",
                        )
                    ),
                    Call("calculate_word_budget_utilization"),
                    Assistant(
                        ("You have used {result} of the word allowance.", "{result}")
                    ),
                ),
            ),
            cases=cases_calculate_word_budget_utilization,
        ),
        Task(
            id="estimate_manuscript_pages",
            traces=(
                (
                    User(
                        (
                            "How many pages will {word_count} words fill at {words_per_page} words a page, counting a partial page?",
                            "A draft is {word_count} words long. At {words_per_page} words per page, estimate its page count by rounding up.",
                        )
                    ),
                    Call("estimate_manuscript_pages"),
                    Assistant(("Set aside {result} pages.", "{result}")),
                ),
            ),
            cases=cases_estimate_manuscript_pages,
        ),
        Task(
            id="estimate_copy_reading_time",
            traces=(
                (
                    User(
                        (
                            "At {words_per_minute} words a minute, how long does it take to read {words_written} words? Round up to a whole minute.",
                            "Budget whole reading minutes for {words_written} words at a pace of {words_per_minute} words per minute, rounding up.",
                        )
                    ),
                    Call("estimate_copy_reading_time"),
                    Assistant(("Budget {result} minutes of reading time.", "{result}")),
                ),
            ),
            cases=cases_estimate_copy_reading_time,
        ),
        Task(
            id="allocate_section_targets",
            traces=(
                (
                    User(
                        (
                            "Split the {word_limit}-word allowance equally across {section_count} sections. What should each section aim for?",
                            "I have {section_count} sections sharing {word_limit} words evenly. Give me the word target per section.",
                        )
                    ),
                    Call("allocate_section_targets"),
                    Assistant(("Aim for {result} words per section.", "{result}")),
                ),
            ),
            cases=cases_allocate_section_targets,
        ),
    ),
)


SIMULATIONS = {
    "publishing_word_budget": (prepare, resolve),
    "calculate_word_budget_utilization": (prepare, calculate_word_budget_utilization),
    "estimate_manuscript_pages": (prepare, estimate_manuscript_pages),
    "estimate_copy_reading_time": (prepare, estimate_copy_reading_time),
    "allocate_section_targets": (prepare, allocate_section_targets),
}
