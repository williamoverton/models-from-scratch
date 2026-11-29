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


SHELVES = {
    "C-101": ("Central", "A-12"),
    "C-102": ("North", "B-04"),
    "C-103": ("East", "C-21"),
    "C-104": ("Central", "D-07"),
    "C-105": ("North", "E-15"),
    "C-106": ("East", "F-09"),
}


def cases(rng, count):
    for _ in range(count):
        yield {"catalog_id": rng.choice(tuple(SHELVES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(catalog_id):
    branch, shelf = SHELVES[catalog_id]
    return f"{branch} branch, shelf {shelf}"


REFERENCE_ONLY = {"C-103", "C-106"}
SUBJECTS = {
    "C-101": "local history",
    "C-102": "gardening",
    "C-103": "regional atlases",
    "C-104": "ceramics",
    "C-105": "birdwatching",
    "C-106": "genealogy",
}
SUPPLIERS = {
    "ILL-101": "Juniper College Library",
    "ILL-102": "Willow Archives",
    "ILL-103": "Westmere Library",
    "ILL-104": "Tern University Library",
}


def resolve_circulation(catalog_id):
    return "reference-only" if catalog_id in REFERENCE_ONLY else "circulating"


def resolve_subject(catalog_id):
    return SUBJECTS[catalog_id]


def shelf_labels_cases(rng, count):
    branches = tuple(sorted({branch for branch, _ in SHELVES.values()}))
    for _ in range(count):
        yield {"branch_name": rng.choice(branches)}


def resolve_shelf_labels(branch_name):
    return ", ".join(
        sorted({shelf for branch, shelf in SHELVES.values() if branch == branch_name})
    )


def supplier_cases(rng, count):
    for _ in range(count):
        yield {"request_id": rng.choice(tuple(SUPPLIERS))}


def resolve_supplier(request_id):
    return SUPPLIERS[request_id]


SCHEMA = Schema(
    id="library_shelf_location",
    tools=(
        Tool(
            id="library_shelf_location",
            names=(
                "lookup_library_shelf",
                "find_book_shelf",
                "get_catalog_shelf_location",
                "lookup_book_branch_and_shelf",
                "find_catalog_location",
                "retrieve_library_shelf",
                "locate_catalog_record",
                "get_book_shelf_location",
                "lookup_catalog_branch",
                "find_library_book_location",
            ),
            descriptions=(
                "Look up the branch and shelf for a catalog ID.",
                "Find a catalog record's branch and shelf location.",
                "Retrieve the library branch and shelf associated with a catalog identifier.",
                "Locate a book's recorded branch and shelf by catalog ID.",
                "Get the shelf and branch for the specified library catalog record.",
                "Find where a cataloged item is shelved.",
                "Look up the recorded location of a library item using its catalog ID.",
                "Return the branch and shelf corresponding to a book ID.",
                "Retrieve the branch and shelf for a selected catalog entry.",
                "Find a library item's recorded shelving location by identifier.",
            ),
            parameters=(Parameter(names=("catalog_id", "book_id")),),
        ),
        Tool(
            id="get_catalog_subject_heading",
            names=("get_catalog_subject_heading",),
            descriptions=("Return the subject heading for a catalog record.",),
            parameters=(Parameter(("catalog_id",)),),
        ),
        Tool(
            id="list_branch_shelf_labels",
            names=("list_branch_shelf_labels",),
            descriptions=("List the shelf labels used by a named branch.",),
            parameters=(Parameter(("branch_name",)),),
        ),
        Tool(
            id="check_catalog_reference_only",
            names=("check_catalog_reference_only",),
            descriptions=(
                "Check whether a catalog entry is reference-only or circulating.",
            ),
            parameters=(Parameter(("catalog_id",)),),
        ),
        Tool(
            id="lookup_interlibrary_source",
            names=("lookup_interlibrary_source",),
            descriptions=("Find the supplying institution for an interlibrary loan.",),
            parameters=(Parameter(("request_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="lookup",
            traces=(
                (
                    User(
                        (
                            "Which branch and shelf hold catalog ID {catalog_id}?",
                            "Find the branch and shelf location for library catalog ID {catalog_id}.",
                            "Where is library catalog item {catalog_id} shelved? Give its branch and shelf.",
                            "Look up both the branch and shelf for the catalog entry {catalog_id}.",
                            "At which library branch and shelf can catalog ID {catalog_id} be found?",
                            "For catalog ID {catalog_id}, report the recorded library branch and shelf.",
                            "Retrieve the library shelving location of {catalog_id}, including branch and shelf.",
                            "What branch and shelf are listed for the library item with catalog ID {catalog_id}?",
                            "Locate catalog record {catalog_id} by its library branch and shelf.",
                            "I need the branch name and shelf associated with library catalog ID {catalog_id}.",
                            "Consult the library catalog for {catalog_id} and give its branch and shelf location.",
                            "Identify the shelf and branch where the library records place {catalog_id}.",
                        )
                    ),
                    Call("library_shelf_location"),
                    Assistant(
                        ("The location is {result}.", "The catalog lists {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="circulation",
            traces=(
                (
                    User(
                        (
                            "May I borrow catalog item {catalog_id} or is it for in-library use only?",
                            "For {catalog_id}, tell me whether the copy circulates or must stay in the library.",
                        )
                    ),
                    Call("check_catalog_reference_only"),
                    Assistant(
                        ("The item is {result}.", "Circulation status: {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="subject",
            traces=(
                (
                    User(
                        (
                            "Which subject heading is recorded for catalog item {catalog_id}?",
                            "I need the catalog topic assigned to {catalog_id}, not a shelf code.",
                        )
                    ),
                    Call("get_catalog_subject_heading"),
                    Assistant(
                        (
                            "Recorded subject heading: {result}.",
                            "The item is indexed under {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="shelf_labels",
            traces=(
                (
                    User(
                        (
                            "List the shelf codes shown for the {branch_name} branch in the sample catalog.",
                            "Which distinct shelf labels are in use at {branch_name}, according to the sample records?",
                        )
                    ),
                    Call("list_branch_shelf_labels"),
                    Assistant(
                        ("Shelf labels: {result}.", "The sample records show {result}.")
                    ),
                ),
            ),
            cases=shelf_labels_cases,
        ),
        Task(
            id="supplier",
            traces=(
                (
                    User(
                        (
                            "What institution supplied the book for interlibrary request {request_id}?",
                            "Who is listed as the lending institution for request {request_id}?",
                        )
                    ),
                    Call("lookup_interlibrary_source"),
                    Assistant(
                        (
                            "The supplying institution is {result}.",
                            "Interlibrary lender: {result}.",
                        )
                    ),
                ),
            ),
            cases=supplier_cases,
        ),
    ),
)


SIMULATIONS = {
    "library_shelf_location": (prepare, resolve),
    "check_catalog_reference_only": (direct_case, resolve_circulation),
    "get_catalog_subject_heading": (direct_case, resolve_subject),
    "list_branch_shelf_labels": (direct_case, resolve_shelf_labels),
    "lookup_interlibrary_source": (direct_case, resolve_supplier),
}
