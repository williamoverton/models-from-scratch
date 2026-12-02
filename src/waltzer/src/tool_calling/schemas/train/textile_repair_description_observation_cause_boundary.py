"""Catalog textile conditions without converting attributed reports into causes."""

from functools import partial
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

MARKS = (
    "pale streak near hem",
    "dark specks at edge",
    "raised threads at fold",
    "shallow crease at border",
    "lighter square in center",
    "uneven fringe",
)
REPORTS = (
    "Volunteer suspected sunlight",
    "Donor recalled a spill",
    "Donor blamed packing tape",
    "Intake aide suspected rubbing",
    "Lender recalled the mark before storage",
    "Intake aide called it new",
    "Lender said no mark was visible",
    "Donor reported {different_mark}",
)


def _fixtures():
    rng = Random(42071)
    ids = iter(rng.sample(range(10000, 99999), 4000))
    objects, reviews, pools = {}, {}, {True: [], False: []}
    for agrees in pools:
        for _ in range(260):
            item = f"TX-{next(ids)}"
            review = f"V-{next(ids)}"
            visible, other = rng.sample(MARKS, 2)
            if agrees:
                other = visible
            stamp = f"2025-{rng.randint(1, 12):02}-{rng.randint(1, 28):02}"
            different_mark = rng.choice([mark for mark in MARKS if mark != visible])
            report = rng.choice(REPORTS).format(different_mark=different_mark)
            caption = rng.choice(
                (
                    "Condition not entered",
                    "Old mark, cause unknown",
                    "See intake slip",
                    "Detail not yet described",
                )
            )
            objects[item] = (visible, review, stamp, report, caption)
            reviews[review] = (
                item,
                rng.choice(("table image", "flat-lay image")),
                other,
            )
            pools[agrees].append(item)
    return objects, reviews, pools


OBJECTS, REVIEWS, POOLS = _fixtures()


def _image(item):
    visible, review, *_ = OBJECTS[item]
    return {"visible": visible, "review": review}


def _intake(item):
    _, _, date, wording, _ = OBJECTS[item]
    return {"date": date, "wording": wording, "cause": "not verified"}


def _review(review):
    item, view, seen = REVIEWS[review]
    return {"source": view, "seen": seen, "agreement": seen == OBJECTS[item][0]}


def _caption(item):
    return {"filed": OBJECTS[item][4]}


def _file(review, text):
    if not _review(review)["agreement"] or text != REVIEWS[review][2]:
        return {"receipt": "not filed"}
    return {"receipt": "visible condition filed"}


def _cases(rng, count, *, agrees=None):
    items = POOLS[True] + POOLS[False] if agrees is None else POOLS[agrees]
    for item in rng.sample(items, count):
        yield {"item": item, "review_ref": OBJECTS[item][1]}


FILE_REQUEST = User(
    (
        "For {item}, file just the visible condition if the second image backs it up. Otherwise leave the entry alone.",
        "Update {item}'s condition field only with wording supported by both views. No guesses about cause.",
        "If the independent image agrees, enter the visible condition for {item}. Don't file wording if the views differ.",
    )
)
IMAGE = Call("image", item="{item}", save_as="image")
REVIEW = Call("review", review="{image.review}", save_as="check")


def _filing(agrees):
    if agrees:
        end = (
            Call("file", review="{image.review}", text="{image.visible}"),
            Assistant(("{result.receipt}: {image.visible}. No cause entered.",)),
        )
    else:
        end = (
            Assistant(
                (
                    "The images differ: {image.visible} versus {check.seen}. I left the entry unchanged.",
                )
            ),
        )
    return Task(
        f"file_{'agrees' if agrees else 'differs'}",
        ((FILE_REQUEST, IMAGE, REVIEW, *end),),
        partial(_cases, agrees=agrees),
    )


ITEM = Parameter(("item", "accession"))
REVIEW_ID = Parameter(("review", "second_image_ref"))
SCHEMA = Schema(
    id="textile_repair_description_observation_cause_boundary",
    offer_all_tools=True,
    tools=(
        Tool(
            "image",
            ("condition_image", "read_detail"),
            (
                "Read the primary condition image and second-view link.",
                "Get visible condition from the detail view.",
            ),
            (ITEM,),
        ),
        Tool(
            "intake",
            ("intake_wording", "read_donor_slip"),
            (
                "Read dated, attributed intake wording.",
                "Retrieve the dated account, not an observed cause.",
            ),
            (ITEM,),
        ),
        Tool(
            "review",
            ("compare_views", "check_second_image"),
            (
                "Compare independent image wording using the second-view reference.",
                "Get the second observation and whether it matches the first.",
            ),
            (REVIEW_ID,),
        ),
        Tool(
            "caption",
            ("filed_caption", "read_condition_field"),
            (
                "Read the currently filed condition caption.",
                "Show the existing condition field, not fresh evidence.",
            ),
            (ITEM,),
        ),
        Tool(
            "file",
            ("file_visible_text", "enter_condition"),
            (
                "File matching visible text with an agreeing second view.",
                "Enter corroborated condition wording only.",
            ),
            (REVIEW_ID, Parameter(("text", "visible_wording"))),
        ),
    ),
    tasks=(
        _filing(True),
        _filing(False),
        Task(
            "separate_sources",
            (
                (
                    User(
                        (
                            "For {item}, read the image first, then separate what's visible from what the intake slip says. Draft only.",
                            "Start with {item}'s detail image and add the dated intake report separately. Don't assign a cause or file anything.",
                            "Start with the image for {item}, then tell me what was reported at intake and when. Keep causes unconfirmed.",
                        )
                    ),
                    IMAGE,
                    Call("intake", item="{item}"),
                    Assistant(
                        (
                            "Visible: {image.visible}. Intake ({result.date}): {result.wording}. Cause not established.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "attributed_words",
            (
                (
                    User(
                        (
                            "Quote the dated intake wording for {item}, not the condition caption.",
                            "What does the intake slip say for {item}, and on what date?",
                            "Read the original dated report for {item}; don't restate it as a finding.",
                        )
                    ),
                    Call("intake", item="{item}"),
                    Assistant(
                        (
                            "Intake, {result.date}: “{result.wording}.” That is a report, not a verified cause.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "current_caption",
            (
                (
                    User(
                        (
                            "What condition wording is already filed for {item}?",
                            "Show the existing catalog caption for {item}, without revising it.",
                            "Read {item}'s condition field as it stands; don't draft a new one.",
                        )
                    ),
                    Call("caption", item="{item}"),
                    Assistant(("Filed condition caption: {result.filed}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "second_view",
            (
                (
                    User(
                        (
                            "Read the second image check {review_ref}. Did the views agree? Don't file anything.",
                            "Check image comparison {review_ref} and tell me what the independent view shows.",
                            "For review {review_ref}, give me the second observation and the agreement flag only.",
                        )
                    ),
                    Call("review", review="{review_ref}"),
                    Assistant(
                        (
                            "Second view ({result.source}): {result.seen}. Views agree: {result.agreement}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "image": (direct_case, _image),
    "intake": (direct_case, _intake),
    "review": (direct_case, _review),
    "caption": (direct_case, _caption),
    "file": (direct_case, _file),
}
