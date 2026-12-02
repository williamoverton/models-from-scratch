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


CATEGORY_LIMITS = {"portrait": 3, "street": 4, "landscape": 5}
CATEGORIES = tuple(CATEGORY_LIMITS)
STATES = ("draft", "draft", "received", "shortlisted", "not selected")
_ENTRY_CODES = tuple(f"E-{number}" for number in range(100, 1000))
_ENTRANTS = tuple(f"F-{number}" for number in range(100, 1000))


def _make_filings():
    # Keep filing records stable across calls without encoding either field in the entry ID.
    rng = Random(413)
    return {
        entry: (rng.choice(_ENTRANTS), rng.choice(CATEGORIES)) for entry in _ENTRY_CODES
    }


_FILINGS = _make_filings()


def _number(code):
    return int(code[2:])


def _entry_cases(rng, count):
    for _ in range(count):
        yield {"entry": rng.choice(_ENTRY_CODES)}


def _category_cases(rng, count):
    for _ in range(count):
        yield {"category": rng.choice(CATEGORIES)}


def _tally_cases(rng, count):
    for _ in range(count):
        yield {"entrant": rng.choice(_ENTRANTS), "category": rng.choice(CATEGORIES)}


def _no_dimensions_cases(rng, count):
    for _ in range(count):
        yield {"entry": f"E-{5 * rng.randint(20, 199)}"}


def submission_status(entry):
    number = _number(entry)
    entrant, category = _FILINGS[entry]
    return {
        "status": STATES[number % len(STATES)],
        "category": category,
        "entrant": entrant,
    }


def _release_counts(number):
    required = (number // 7) % 4
    missing = required > 0 and number % 5 in (0, 1) and number % 2 == 0
    return required - missing, required


def release_status(entry):
    on_file, required = _release_counts(_number(entry))
    if required == 0:
        return "no model release required"
    return f"{on_file} of {required} required model releases on file"


def entry_limit(category):
    return str(CATEGORY_LIMITS[category])


def _category_count(entrant, category):
    number = _number(entrant)
    limit = CATEGORY_LIMITS[category]
    count = 1 + (number // 5 + CATEGORIES.index(category)) % limit
    if number % 10 == 1:
        count = limit + 1
    return count


def category_tally(entrant, category):
    return str(_category_count(entrant, category))


def intake_checklist(entry):
    number = _number(entry)
    entrant, category = _FILINGS[entry]
    issues = []
    if number % 5 == 0:
        issues.append("print dimensions missing")
    on_file, required = _release_counts(number)
    if on_file < required:
        issues.append("one model release missing")
    count = _category_count(entrant, category)
    limit = CATEGORY_LIMITS[category]
    if count > limit:
        issues.append(f"{count} active {category} entries against a limit of {limit}")
    return "; ".join(issues) if issues else "no intake items missing or over limit"


ENTRY = Parameter(("entry", "submission_id", "entry_code"))
CATEGORY = Parameter(("category", "division", "show_section"))
SIMULATIONS = {
    "status": (direct_case, submission_status),
    "releases": (direct_case, release_status),
    "limit": (direct_case, entry_limit),
    "tally": (direct_case, category_tally),
    "checklist": (direct_case, intake_checklist),
}

SCHEMA = Schema(
    id="photography_exhibition_submission",
    tools=(
        Tool(
            "status",
            (
                "get_photo_entry_status",
                "lookup_submission_stage",
                "read_exhibition_entry",
            ),
            (
                "Read the review status, category and entrant on an exhibition submission.",
                "Find what stage the entry has reached and where it is filed.",
                "Look up the entry's currently recorded decision and filing details.",
            ),
            (ENTRY,),
        ),
        Tool(
            "releases",
            (
                "check_entry_model_releases",
                "lookup_release_coverage",
                "read_subject_permissions",
            ),
            (
                "Compare model releases on file with those required for an entry.",
                "Read whether the pictured subjects' forms are required, present or missing.",
                "Inspect model-release paperwork without changing the review state.",
            ),
            (ENTRY,),
        ),
        Tool(
            "limit",
            (
                "get_exhibition_entry_cap",
                "lookup_category_limit",
                "read_division_maximum",
            ),
            (
                "Read the entry cap per photographer for a category.",
                "Look up how many submissions each entrant is allowed in the given section.",
                "Return the category's published per-person maximum.",
            ),
            (CATEGORY,),
        ),
        Tool(
            "tally",
            (
                "count_active_photo_entries",
                "get_entrant_category_total",
                "tally_section_submissions",
            ),
            (
                "Count a photographer's active entries, including drafts, in a category.",
                "Return the number currently on file for an entrant in a given section.",
                "Look up the photographer's actual active total, not the published cap.",
            ),
            (Parameter(("entrant", "photographer_id", "exhibitor_code")), CATEGORY),
        ),
        Tool(
            "checklist",
            (
                "check_exhibition_intake",
                "review_entry_requirements",
                "get_submission_gaps",
            ),
            (
                "Report missing intake information or excess entries; never accept a submission.",
                "Read the dimensions, release and category checks for this entry.",
                "Audit a submission for checklist issues without moving it to judging.",
            ),
            (ENTRY,),
        ),
    ),
    tasks=(
        Task(
            "review_stage",
            (
                (
                    User(
                        (
                            "Where does {entry} stand in the review?",
                            "For {entry}, what stage is on file? I need the actual status.",
                            "Check the exhibition record for {entry}. Has the jury made a decision yet?",
                        )
                    ),
                    Call("status", entry="{entry}"),
                    Assistant(("{entry} is currently marked {result.status}.",)),
                ),
            ),
            _entry_cases,
        ),
        Task(
            "subjects_paperwork",
            (
                (
                    User(
                        (
                            "Where does {entry} stand on permission forms for the people in it?",
                            "For {entry}, are the model releases all there or do we need another one?",
                            "Check the exhibition record for {entry}. I need the forms situation, not the jury's decision.",
                        )
                    ),
                    Call("releases", entry="{entry}"),
                    Assistant(("Model releases for {entry}: {result}.",)),
                ),
            ),
            _entry_cases,
        ),
        Task(
            "published_maximum",
            (
                (
                    User(
                        (
                            "How many {category} entries are permitted per photographer?",
                            "What's the most someone can submit to the {category} section?",
                            "I'm checking the exhibition rules. What is the per-person maximum for {category}?",
                        )
                    ),
                    Call("limit", category="{category}"),
                    Assistant(("The {category} cap is {result} per photographer.",)),
                ),
            ),
            _category_cases,
        ),
        Task(
            "actual_total",
            (
                (
                    User(
                        (
                            "How many {category} entries does {entrant} already have on file? Include drafts.",
                            "What's {entrant}'s current count in {category}, counting unfinished entries too?",
                            "I'm checking the exhibition roster. How many active {category} submissions belong to {entrant}?",
                        )
                    ),
                    Call("tally", entrant="{entrant}", category="{category}"),
                    Assistant(("{entrant} has {result} active {category} entries.",)),
                ),
            ),
            _tally_cases,
        ),
        Task(
            "compare_with_category_cap",
            (
                (
                    User(
                        (
                            "For the category where {entry} is filed, give me this photographer's active count and the per-person cap.",
                            "Use {entry} to identify the photographer and category, then tell me how many entries they have there and how many are allowed.",
                            "Compare the entrant's total in {entry}'s section with that section's limit. Include drafts and give both figures.",
                        )
                    ),
                    Call("status", entry="{entry}", save_as="filing"),
                    Call(
                        "tally",
                        entrant="{filing.entrant}",
                        category="{filing.category}",
                        save_as="total",
                    ),
                    Call("limit", category="{filing.category}"),
                    Assistant(
                        (
                            "{filing.entrant} has {total} active {filing.category} entries. The cap is {result}.",
                        )
                    ),
                ),
            ),
            _entry_cases,
        ),
        Task(
            "readiness_only",
            (
                (
                    User(
                        (
                            "Is anything holding up {entry} at intake? Don't make a jury decision.",
                            "Check {entry} for anything the photographer needs to fix before judging.",
                            "For {entry}, run through the entry requirements and tell me what isn't met. Leave its status alone.",
                        )
                    ),
                    Call("checklist", entry="{entry}"),
                    Assistant(
                        (
                            "Intake check for {entry}: {result}. Review status unchanged.",
                        )
                    ),
                ),
            ),
            _entry_cases,
        ),
        Task(
            "ask_for_missing_dimensions",
            (
                (
                    User(
                        (
                            "Can {entry} go to the jury? If dimensions are missing, ask me for them instead of advancing it.",
                            "Before {entry} moves along, check the submission. If we don't have print dimensions, ask me rather than assuming a size.",
                            "Please don't pass {entry} as complete if there's no print size on the form. Check and ask me if needed.",
                        )
                    ),
                    Call("checklist", entry="{entry}"),
                    Assistant(
                        (
                            "{entry} wasn't advanced. Intake notes: {result}. What are the print width and height, with units?",
                        )
                    ),
                ),
            ),
            _no_dimensions_cases,
        ),
    ),
)
