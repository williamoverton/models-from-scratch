"""Do not turn missing calligraphy evidence into assessed weakness."""

from functools import partial
from itertools import cycle, product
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


_RUBRIC = {
    "baseline alignment": (
        "foot and baseline guide",
        "stroke foot drifts off guide",
        "foot meets the guide",
        "bottom crop omits guide",
    ),
    "shade taper": (
        "whole release stroke",
        "stays broad until lift",
        "narrows before lift",
        "lift is out of frame",
    ),
    "nib rotation": (
        "nib face through turn",
        "nib twists during turn",
        "nib angle holds",
        "fingers cover nib at turn",
    ),
    "counter space": (
        "complete inner contour",
        "counter nearly closes",
        "inner contour stays open",
        "glare obscures inner edge",
    ),
    "crossbar placement": (
        "crossbar and waist guide",
        "bar sits above guide",
        "bar crosses waist guide",
        "waist guide is hidden",
    ),
    "edge clarity": (
        "focused outer stroke edge",
        "outer edge feathers",
        "edge stays clean",
        "outer edge is out of focus",
    ),
}

_rng = Random(59348)
_refs = iter(f"{n:05x}" for n in _rng.sample(range(0x10000, 0xFFFFF), 4800))
_REVIEWS, _DRAFTS, _STORED = {}, {}, {}
_COHORTS = ("weak", "hidden", "unsigned", "meets")
_scenes = list(
    product(
        _RUBRIC,
        (
            "overhead still",
            "side clip",
            "oblique crop",
            "slowed replay",
            "desk scan",
            "close frame",
        ),
        (
            "uncial line",
            "italic sample",
            "roundhand drill",
            "gothic study",
            "brush warmup",
            "foundational copy",
        ),
    )
)
_scene_streams = {
    cohort: cycle(_rng.sample(_scenes, len(_scenes))) for cohort in _COHORTS
}
for _review, _frame, _draft, _receipt in zip(_refs, _refs, _refs, _refs, strict=True):
    _cohort = _COHORTS[len(_REVIEWS) % len(_COHORTS)]
    _criterion, _angle, _sample = next(_scene_streams[_cohort])
    _neighbor = _rng.choice(tuple(item for item in _RUBRIC if item != _criterion))
    _requirement, _weak, _met, _obstruction = _RUBRIC[_criterion]
    _visible = _obstruction if _cohort == "hidden" else f"{_requirement} visible"
    _assessment = {"weak": _weak, "hidden": None, "unsigned": None, "meets": _met}[
        _cohort
    ]
    _REVIEWS[_review] = (
        _criterion,
        _frame,
        _angle,
        _sample,
        _cohort,
        _visible,
        _assessment,
        _draft,
    )
    if _cohort == "weak":
        _DRAFTS[_draft] = (_receipt, _criterion, _frame, f"weak: {_weak}")
        _STORED[_receipt] = (
            _neighbor if _rng.randrange(11) == 0 else _criterion,
            _frame,
            "not observed" if _rng.randrange(8) == 0 else f"weak: {_weak}",
        )


def _capture(review):
    _, frame, angle, sample, _, visible, _, _ = _REVIEWS[review]
    return {"frame": frame, "capture": f"{sample}, {angle}: {visible}."}


def _rubric(criterion):
    requirement, weak, met, _ = _RUBRIC[criterion]
    return {
        "evidence_needed": requirement,
        "distinction": f"'{weak}' is weak; '{met}' meets the criterion.",
    }


def _assess(review, criterion):
    actual, frame, _, _, cohort, visible, assessment, draft = _REVIEWS[review]
    if criterion != actual:
        return {"finding": f"No assessment on this review for {criterion}."}
    evidence = f"{frame}: {visible}."
    if cohort == "hidden":
        return {"finding": f"Not observed. {evidence} No weakness assessed."}
    if assessment is None:
        return {"finding": f"{evidence} No instructor assessment on record."}
    if cohort == "meets":
        return {"finding": f"{evidence} Instructor marked meets: {assessment}."}
    return {
        "finding": f"{evidence} Instructor marked weak: {assessment}.",
        "frame": frame,
        "rating": f"weak: {assessment}",
        "draft": draft,
    }


def _file(draft):
    return {"receipt": _DRAFTS[draft][0]}


def _verify(receipt, criterion, frame, rating):
    actual_criterion, source, actual_rating = _STORED[receipt]
    if (actual_criterion, source, actual_rating) == (criterion, frame, rating):
        return {"finding": "Criterion, source frame and assessed rating match."}
    return {
        "finding": f"Mismatch: stored {actual_criterion}, source {source}, rating '{actual_rating}'."
    }


_BY_COHORT = {
    cohort: tuple(review for review, row in _REVIEWS.items() if row[4] == cohort)
    for cohort in _COHORTS
}
_GUIDE_SCENES = tuple(
    {(row[0], row[2], row[3]): review for review, row in _REVIEWS.items()}.values()
)


def _cases(rng, count, *, mode="all"):
    if mode == "audit":
        population = tuple(_DRAFTS)
    elif mode == "guide":
        population = _GUIDE_SCENES
    else:
        population = _BY_COHORT.get(mode, tuple(_REVIEWS))
    for ref in rng.sample(population, count):
        if mode == "audit":
            receipt, criterion, frame, rating = _DRAFTS[ref]
            yield dict(receipt=receipt, criterion=criterion, frame=frame, rating=rating)
        else:
            criterion, _, angle, sample, _, _, _, _ = _REVIEWS[ref]
            yield {
                "review": ref,
                "criterion": criterion,
                "angle": angle,
                "sample": sample,
            }


_FILE = User(
    (
        "For {criterion} on {review}, file and verify a weakness only if the evidence is visible and the instructor marked it weak. Otherwise leave it alone.",
        "Save a weak finding for {criterion} on review {review} only with adequate visibility and an instructor weakness assessment. Check the saved record.",
        "If {review} shows {criterion} and a reviewed weak result actually exists, file and verify it. Don't record a weakness from missing evidence.",
    )
)
_ASSESS = Call(
    "assess", review="{review}", criterion="{criterion}", save_as="evaluation"
)
_HOLD = (_FILE, _ASSESS, Assistant(("{evaluation.finding} No weakness filed.",)))


def _tool(key, names, descriptions, *params):
    return Tool(key, names, descriptions, tuple(Parameter(p) for p in params))


_REVIEW = ("review", "practice_review")
_CRITERION = ("criterion", "rubric_item")
_RECEIPT = ("receipt", "weakness_entry")
_FRAME = ("frame", "source_capture")
_RATING = ("rating", "expected_finding")
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("capture", _capture),
        ("rubric", _rubric),
        ("assess", _assess),
        ("file", _file),
        ("verify", _verify),
    )
}
SCHEMA = Schema(
    "calligraphy_teaching_rubric_not_observed",
    (
        _tool(
            "capture",
            ("inspect_rubric_capture", "read_practice_frame"),
            (
                "Read what the submitted capture actually shows.",
                "Inspect the review's frame and visibility limits without grading.",
            ),
            _REVIEW,
        ),
        _tool(
            "rubric",
            ("get_criterion_guide", "read_scoring_definition"),
            (
                "Look up what evidence a rubric item requires.",
                "Read the rubric definition and its weak versus meets examples.",
            ),
            _CRITERION,
        ),
        _tool(
            "assess",
            ("resolve_rubric_evidence", "preview_criterion_finding"),
            (
                "Read the criterion's visibility and recorded instructor finding.",
                "Check if the exact criterion has observable, assessed evidence.",
            ),
            _REVIEW,
            _CRITERION,
        ),
        _tool(
            "file",
            ("file_rubric_weakness", "save_supported_finding"),
            (
                "Save an eligible, authorized weakness draft.",
                "File the recorded weak finding with its source frame.",
            ),
            ("draft", "weakness_preview"),
        ),
        _tool(
            "verify",
            ("verify_rubric_finding", "compare_saved_weakness"),
            (
                "Check stored criterion, frame and rating against expected values.",
                "Independently read back a weakness entry and compare it.",
            ),
            _RECEIPT,
            _CRITERION,
            _FRAME,
            _RATING,
        ),
    ),
    (
        Task(
            "capture_only",
            (
                (
                    User(
                        (
                            "What can you actually see in review {review}? Don't score it.",
                            "Inspect the frame on {review} for visibility only.",
                            "Read the capture evidence at {review} without classifying it.",
                        )
                    ),
                    Call("capture", review="{review}"),
                    Assistant(("Frame {result.frame}: {result.capture}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "criterion_definition",
            (
                (
                    User(
                        (
                            "On {review} ({sample}, {angle}), I only need the rubric definition for {criterion}.",
                            "Before looking at {review}, what's required to assess {criterion} on a {sample} from a {angle}? Use the rubric only.",
                            "For {review}, a {sample} shown by {angle}, remind me how the guide distinguishes weak from meets for {criterion}. No assessment.",
                        )
                    ),
                    Call("rubric", criterion="{criterion}"),
                    Assistant(
                        ("Needs: {result.evidence_needed}. {result.distinction}",)
                    ),
                ),
            ),
            partial(_cases, mode="guide"),
        ),
        Task(
            "read_assessment_status",
            (
                (
                    User(
                        (
                            "Tell me whether {criterion} was meaningfully assessed on {review}; don't save anything.",
                            "What can the recorded evidence for {criterion} on {review} support? Read only.",
                            "Resolve the rubric finding for {criterion} on {review} without filing.",
                        )
                    ),
                    _ASSESS,
                    Assistant(("{evaluation.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "save_weakness",
            (
                (
                    _FILE,
                    _ASSESS,
                    Call("file", draft="{evaluation.draft}", save_as="saved"),
                    Call(
                        "verify",
                        receipt="{saved.receipt}",
                        criterion="{criterion}",
                        frame="{evaluation.frame}",
                        rating="{evaluation.rating}",
                    ),
                    Assistant(("Entry {saved.receipt}: {result.finding}",)),
                ),
            ),
            partial(_cases, mode="weak"),
        ),
        Task("withhold_unseen", (_HOLD,), partial(_cases, mode="hidden")),
        Task("withhold_unassessed", (_HOLD,), partial(_cases, mode="unsigned")),
        Task("withhold_meets", (_HOLD,), partial(_cases, mode="meets")),
        Task(
            "stored_finding",
            (
                (
                    User(
                        (
                            "Verify {receipt}: {criterion}, frame {frame}, rating '{rating}'. No changes.",
                            "Does {receipt} store '{rating}' on {criterion} using {frame}?",
                            "Compare entry {receipt} to my expected {criterion}, {frame}, '{rating}'.",
                        )
                    ),
                    Call(
                        "verify",
                        receipt="{receipt}",
                        criterion="{criterion}",
                        frame="{frame}",
                        rating="{rating}",
                    ),
                    Assistant(("{result.finding}",)),
                ),
            ),
            partial(_cases, mode="audit"),
        ),
    ),
    offer_all_tools=True,
)
