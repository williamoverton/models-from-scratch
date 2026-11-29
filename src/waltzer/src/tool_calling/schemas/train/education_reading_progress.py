from decimal import Decimal, ROUND_HALF_UP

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
        total = rng.randint(80, 500)
        yield {"last_page": str(rng.randint(0, total)), "total": str(total)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(last_page, total):
    return str(int(total) - int(last_page))


CHAPTER_COUNTS = {
    "The Glass Orchard": 12,
    "Westbound at Dawn": 18,
    "A Map of Rain": 9,
    "Lanterns at Low Tide": 24,
}


def read_percent_cases(rng, count):
    for case in cases(rng, count):
        yield {"total_pages": case["total"], "last_page": case["last_page"]}


def next_page_cases(rng, count):
    for _ in range(count):
        yield {"last_page": str(rng.randint(0, 479))}


def chapter_count_cases(rng, count):
    for _ in range(count):
        yield {"book_title": rng.choice(tuple(CHAPTER_COUNTS))}


def length_band_cases(rng, count):
    for case in cases(rng, count):
        yield {"total_pages": case["total"]}


def resolve_calculate_read_percent(total_pages, last_page):
    percent = Decimal(last_page) * 100 / Decimal(total_pages)
    return f"{percent.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def resolve_find_next_page_number(last_page):
    return str(int(last_page) + 1)


def resolve_get_book_chapter_count(book_title):
    return str(CHAPTER_COUNTS[book_title])


def resolve_classify_book_length(total_pages):
    pages = int(total_pages)
    if pages < 150:
        return "short"
    return "medium" if pages < 300 else "long"


SCHEMA = Schema(
    id="education_reading_progress",
    tools=(
        Tool(
            id="education_reading_progress",
            names=(
                "calculate_pages_remaining",
                "compute_reading_remaining",
                "compute_pages_remaining",
                "count_unread_pages",
                "calculate_unread_pages",
                "get_reading_remaining",
                "subtract_pages_read",
                "remaining_book_pages",
                "find_unread_page_count",
                "calculate_book_pages_remaining",
            ),
            descriptions=(
                "Subtract the last page read from the total page count.",
                "Calculate the number of unread pages.",
                "Compute total pages minus the last page read.",
                "Count unread pages by subtracting the last page read from the total.",
                "Calculate unread pages from total pages and last page read.",
                "Get reading remaining as total minus last page read.",
                "Return the difference between total pages and the last page read.",
                "Return book pages remaining after the last page read.",
                "Find the unread page count using total and last page read.",
                "Calculate remaining book pages as total minus last page read.",
            ),
            parameters=(
                Parameter(names=("last_page", "last_page_read")),
                Parameter(names=("total", "total_pages")),
            ),
        ),
        Tool(
            id="calculate_read_percent",
            names=("calculate_read_percent",),
            descriptions=("Express completed reading as a percentage.",),
            parameters=(
                Parameter(("total_pages",)),
                Parameter(("last_page",)),
            ),
        ),
        Tool(
            id="find_next_page_number",
            names=("find_next_page_number",),
            descriptions=("Return the number immediately after the bookmark.",),
            parameters=(Parameter(("last_page",)),),
        ),
        Tool(
            id="get_book_chapter_count",
            names=("get_book_chapter_count",),
            descriptions=("Look up the number of chapters in a book.",),
            parameters=(Parameter(("book_title",)),),
        ),
        Tool(
            id="classify_book_length",
            names=("classify_book_length",),
            descriptions=("Group books into length bands by page count.",),
            parameters=(Parameter(("total_pages",)),),
        ),
    ),
    tasks=(
        Task(
            id="remaining",
            traces=(
                (
                    User(
                        (
                            "A book has {total} pages. The student has read through page {last_page}; page 0 means none read. How many pages remain?",
                            "The book is {total} pages long and the student finished page {last_page}. Page 0 means nothing has been read. How many pages are unread?",
                            "How many pages are left in a {total}-page book after reading through page {last_page}? Treat page 0 as none read.",
                            "A reader has reached page {last_page} of {total}; page 0 indicates no pages read. Find the remaining pages.",
                            "Subtract the last page read, {last_page}, from the book's {total} pages; page 0 means none read. How many remain?",
                            "Of a book's {total} pages, the student read through page {last_page}, or none if it is 0. Count the pages left.",
                            "Reading progress: last page {last_page}, total pages {total}. Page 0 represents no reading. What remains?",
                            "The student completed page {last_page} in a {total}-page book; 0 means no pages completed. How many pages still need reading?",
                            "Given {total} total pages and {last_page} as the last page read (0 means none), calculate unread pages.",
                            "For a book with {total} pages, find the pages after page {last_page}; if {last_page} is 0, none were read.",
                            "A student is at the end of page {last_page} in a {total}-page book. If the page is 0, nothing was read. How many pages are left?",
                        )
                    ),
                    Call("education_reading_progress"),
                    Assistant(("There are {result} pages remaining.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="read_percent",
            traces=(
                (
                    User(
                        (
                            "I’ve read through page {last_page} of a {total_pages}-page book. What percentage is finished, to one decimal place?",
                            "Of {total_pages} pages, I have read {last_page}. Give the percentage read rounded to the nearest tenth.",
                        )
                    ),
                    Call("calculate_read_percent"),
                    Assistant(("The book is {result} complete.",)),
                ),
            ),
            cases=read_percent_cases,
        ),
        Task(
            id="next_page",
            traces=(
                (
                    User(
                        (
                            "My bookmark marks page {last_page} as the last page read. What page should I start on next?",
                            "What page number comes right after my bookmark at page {last_page}?",
                        )
                    ),
                    Call("find_next_page_number"),
                    Assistant(("Continue on page {result}.",)),
                ),
            ),
            cases=next_page_cases,
        ),
        Task(
            id="chapters",
            traces=(
                (
                    User(
                        (
                            'How many chapters does "{book_title}" have according to the sample catalog?',
                            'Read the chapter total for "{book_title}" from the sample book catalog.',
                        )
                    ),
                    Call("get_book_chapter_count"),
                    Assistant(("The catalog lists {result} chapters.",)),
                ),
            ),
            cases=chapter_count_cases,
        ),
        Task(
            id="length_band",
            traces=(
                (
                    User(
                        (
                            "A book has {total_pages} pages. Is it short (under 150), medium (150–299), or long (300 or more)?",
                            "Label this {total_pages}-page book using the library bands: short below 150 pages, medium up to 299, and long from 300 onward.",
                        )
                    ),
                    Call("classify_book_length"),
                    Assistant(("The book is classified as {result}.",)),
                ),
            ),
            cases=length_band_cases,
        ),
    ),
)


SIMULATIONS = {
    "education_reading_progress": (prepare, resolve),
    "calculate_read_percent": (direct_case, resolve_calculate_read_percent),
    "find_next_page_number": (direct_case, resolve_find_next_page_number),
    "get_book_chapter_count": (direct_case, resolve_get_book_chapter_count),
    "classify_book_length": (direct_case, resolve_classify_book_length),
}
